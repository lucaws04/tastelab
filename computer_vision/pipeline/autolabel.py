import os
import cv2
import torch
import csv
import numpy as np
from torchvision import models, transforms
from ultralytics import YOLO
from tqdm import tqdm
from filterpy.kalman import KalmanFilter

def run_tracking(video_paths):

    OUTPUT_DIR = "Total_Output2"
    YOLO_MODEL = "yolov8n.pt"
    CONFIDENCE = 0.5

    IOU_THRESHOLD = 0.3
    SIMILARITY_THRESHOLD = 0.5
    MAX_AGE = 30

    MIN_ASPECT = 0.3
    MAX_ASPECT = 3.0

    FORCE_CPU = False

    CROP_CAMERAS = {1, 3}

    CSV_PATH = os.path.join(OUTPUT_DIR, "combined_captures.csv")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def xyxy_to_xywh(xyxy):
        x1, y1, x2, y2 = xyxy
        w = x2 - x1
        h = y2 - y1
        x = x1 + w / 2
        y = y1 + h / 2
        return np.array([x, y, w, h], dtype=float)

    def xywh_to_xyxy(xywh):
        x, y, w, h = xywh
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return np.array([x1, y1, x2, y2], dtype=float)

    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        interArea = interW * interH

        boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
        boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

        denom = boxAArea + boxBArea - interArea
        if denom <= 0:
            return 0.0
        return interArea / denom

    def cosine_similarity(a, b):
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if b.ndim == 1:
            b = b.reshape(1, -1)

        a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)

        return float(np.dot(a_norm, b_norm.T).squeeze())

    device = "cuda" if torch.cuda.is_available() and not FORCE_CPU else "cpu"
    print("Using device:", device)

    reid_model = models.resnet50(pretrained=True)
    reid_model.fc = torch.nn.Identity()
    reid_model.eval()
    reid_model.to(device)

    reid_tf = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225]),
    ])

    def get_embedding(img_bgr):
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = transforms.ToPILImage()(img)
        tensor = reid_tf(pil).unsqueeze(0).to(device)

        with torch.no_grad():
            feat = reid_model(tensor)

        feat = feat.cpu().numpy().squeeze()
        feat = feat / (np.linalg.norm(feat) + 1e-6)
        return feat

    class KalmanTrack:
        def __init__(self, track_id, bbox_xyxy, embedding):
            self.id = track_id
            self.kf = self._init_kf(bbox_xyxy)
            self.embedding = embedding
            self.age = 0
            self.time_since_update = 0
            self.last_bbox = bbox_xyxy.copy()

        def _init_kf(self, bbox):
            kf = KalmanFilter(dim_x=8, dim_z=4)

            kf.F = np.array([
                [1,0,0,0,1,0,0,0],
                [0,1,0,0,0,1,0,0],
                [0,0,1,0,0,0,1,0],
                [0,0,0,1,0,0,0,1],
                [0,0,0,0,1,0,0,0],
                [0,0,0,0,0,1,0,0],
                [0,0,0,0,0,0,1,0],
                [0,0,0,0,0,0,0,1],
            ])

            kf.H = np.eye(4, 8)
            kf.P *= 10.0
            kf.R *= 1.0
            kf.Q *= 0.01

            xywh = xyxy_to_xywh(bbox)
            kf.x[:4] = xywh.reshape((4,1))
            return kf

        def predict(self):
            self.kf.predict()
            self.age += 1
            self.time_since_update += 1

            pred_xywh = self.kf.x[:4].reshape(-1)
            self.last_bbox = xywh_to_xyxy(pred_xywh)
            return self.last_bbox

        def update(self, bbox_xyxy, embedding):
            xywh = xyxy_to_xywh(bbox_xyxy)
            self.kf.update(xywh.reshape((4,1)))
            self.embedding = embedding
            self.time_since_update = 0
            self.last_bbox = bbox_xyxy.copy()

    yolo = YOLO(YOLO_MODEL)

    csv_file = open(CSV_PATH, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["camera", "image_name", "track_id", "frame", "timestamp_sec"])

    for cam_idx, video_path in enumerate(video_paths, start=1):

        camera_name = f"camera_{cam_idx}"
        cam_out_dir = os.path.join(OUTPUT_DIR, camera_name)
        os.makedirs(cam_out_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        proc_w = int(width * 2 / 3)

        tracks = []
        next_id = 0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pbar = tqdm(total=total_frames, desc=camera_name)

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            pbar.update(1)
            timestamp_sec = frame_idx / fps

            if cam_idx in CROP_CAMERAS:
                proc_frame = frame[:, :proc_w]
            else:
                proc_frame = frame

            results = yolo.predict(proc_frame, conf=CONFIDENCE, device=device, verbose=False)

            detections = []
            for res in results:
                for box in res.boxes:
                    cls = int(box.cls.cpu().numpy().flatten()[0])
                    if cls != 0:
                        continue

                    xyxy = box.xyxy.cpu().numpy().flatten()
                    if np.any(np.isnan(xyxy)):
                        continue

                    x1, y1, x2, y2 = xyxy
                    if x2 <= x1 or y2 <= y1:
                        continue

                    detections.append(np.array([x1, y1, x2, y2], dtype=float))

            valid_dets = []
            det_embeddings = []

            for det in detections:
                x1, y1, x2, y2 = det.astype(int)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                h, w = crop.shape[:2]
                aspect = w / float(h)
                if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
                    continue

                emb = get_embedding(crop)
                valid_dets.append(det)
                det_embeddings.append(emb)

            for tr in tracks:
                tr.predict()

            new_tracks = []

            for i, det in enumerate(valid_dets):
                best_iou_val = 0
                best_tr = None

                for tr in tracks:
                    iou_val = iou(tr.last_bbox, det)
                    if iou_val > best_iou_val:
                        best_iou_val = iou_val
                        best_tr = tr

                if best_iou_val >= IOU_THRESHOLD:
                    sim = cosine_similarity(best_tr.embedding, det_embeddings[i])

                    if sim >= SIMILARITY_THRESHOLD:
                        best_tr.update(det, det_embeddings[i])
                    else:
                        new_tracks.append(KalmanTrack(next_id, det, det_embeddings[i]))
                        next_id += 1
                else:
                    new_tracks.append(KalmanTrack(next_id, det, det_embeddings[i]))
                    next_id += 1

            survivors = []
            for tr in tracks:
                if tr.time_since_update <= MAX_AGE:
                    survivors.append(tr)

            tracks = survivors + new_tracks

            for tr in tracks:
                x1, y1, x2, y2 = tr.last_bbox.astype(int)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                out_dir = os.path.join(cam_out_dir, f"id_{tr.id}")
                os.makedirs(out_dir, exist_ok=True)

                filename = f"{camera_name}_frame_{frame_idx:06d}.jpg"
                out_path = os.path.join(out_dir, filename)
                cv2.imwrite(out_path, crop)

                csv_writer.writerow([
                    camera_name,
                    filename,
                    tr.id,
                    frame_idx,
                    round(timestamp_sec, 3)
                ])

        pbar.close()
        cap.release()

    csv_file.close()

    print("All cameras processed")
    print("Combined CSV saved to:", CSV_PATH)
