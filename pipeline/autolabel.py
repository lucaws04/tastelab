# -----------------------------------------------------------------------
# autolabel.py
# -----------------------------------------------------------------------

import csv
import os

import cv2
import numpy as np
import torch
from filterpy.kalman import KalmanFilter
from torchvision import models, transforms
from tqdm import tqdm
from ultralytics import YOLO


def run_tracking(video_paths, output_dir, logger=print, camera_name=None):
    # Use print if no logger provided
    if logger is None:
        logger = print

    OUTPUT_DIR = output_dir
    YOLO_MODEL = "yolov8n.pt"
    CONFIDENCE = 0.5

    IOU_THRESHOLD = 0.3
    SIMILARITY_THRESHOLD = 0.5
    MAX_AGE = 30

    MIN_ASPECT = 0.3
    MAX_ASPECT = 3.0

    FORCE_CPU = False

    CSV_PATH = os.path.join(OUTPUT_DIR, "combined_captures.csv")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger(f"=== Starting tracking pipeline ===")
    logger(f"Output directory: {OUTPUT_DIR}")
    logger(f"Videos to process: {len(video_paths)}")

    logger(f"\n📹 Video files:")
    for i, vp in enumerate(video_paths, 1):
        logger(f"  [{i}] {os.path.basename(vp)}")
    logger("")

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
    logger(f"Using device: {device}")

    logger("Loading ReID model (ResNet50)...")
    reid_model = models.resnet50(pretrained=True)
    reid_model.fc = torch.nn.Identity()
    reid_model.eval()
    reid_model.to(device)
    logger("ReID model loaded")

    reid_tf = transforms.Compose(
        [
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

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

            kf.F = np.array(
                [
                    [1, 0, 0, 0, 1, 0, 0, 0],
                    [0, 1, 0, 0, 0, 1, 0, 0],
                    [0, 0, 1, 0, 0, 0, 1, 0],
                    [0, 0, 0, 1, 0, 0, 0, 1],
                    [0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 0, 0, 0, 1],
                ]
            )

            kf.H = np.eye(4, 8)
            kf.P *= 10.0
            kf.R *= 1.0
            kf.Q *= 0.01

            xywh = xyxy_to_xywh(bbox)
            kf.x[:4] = xywh.reshape((4, 1))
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
            self.kf.update(xywh.reshape((4, 1)))
            self.embedding = embedding
            self.time_since_update = 0
            self.last_bbox = bbox_xyxy.copy()

    logger("Loading YOLO model...")
    yolo = YOLO(YOLO_MODEL)
    logger("YOLO model loaded")

    csv_file = open(CSV_PATH, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["camera", "image_name", "track_id", "frame", "timestamp_sec"])

    total_tracks_all = 0
    total_crops_all = 0

    for cam_idx, video_path in enumerate(video_paths, start=1):
        # Use provided camera_name if given, otherwise use cam_idx
        if camera_name:
            cam_name = camera_name
        else:
            cam_name = f"camera_{cam_idx}"

        cam_out_dir = os.path.join(OUTPUT_DIR, cam_name)
        os.makedirs(cam_out_dir, exist_ok=True)

        video_basename = os.path.basename(video_path).lower()
        needs_crop = False
        crop_reason = "No cropping needed"

        if "part_2_video3" in video_basename:
            needs_crop = True
            crop_reason = "Camera position 1 (part_2_video3)"
        elif "_video2" in video_basename and "part_2" not in video_basename:
            needs_crop = True
            crop_reason = "Camera position 3 (video2)"

        logger(f"\n{'='*60}")
        logger(f"📹 Camera {cam_idx}/{len(video_paths)}: {cam_name}")
        logger(f"   File: {video_basename}")
        logger(f"   Full path: {video_path}")
        logger(f"   Output: {cam_out_dir}")
        logger(f"   Cropping: {'YES' if needs_crop else 'NO'} ({crop_reason})")
        logger(f"{'='*60}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0

        logger(f"  Resolution: {width}x{height}")
        logger(f"  FPS: {fps:.2f}")
        logger(f"  Total frames: {total_frames}")
        logger(f"  Duration: {duration_sec:.1f}s")

        proc_w = int(width * 2 / 3)
        if needs_crop:
            logger(f"  🔍 Will crop to left {proc_w}px for each frame")

        tracks = []
        next_id = 0
        frame_detections = 0
        crops_saved = 0

        pbar = tqdm(total=total_frames, desc=f"{camera_name} ({video_basename})")

        frame_idx = 0
        log_interval = max(1, total_frames // 10)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            pbar.update(1)
            timestamp_sec = frame_idx / fps

            # Apply cropping based on needs_crop flag (determined once above)
            if needs_crop:
                proc_frame = frame[:, :proc_w]
            else:
                proc_frame = frame
            if proc_frame is None or proc_frame.size == 0:
                logger(f"⚠ Empty frame at index {frame_idx}, skipping")
                continue

            results = yolo.predict(
                proc_frame, conf=CONFIDENCE, device=device, verbose=False
            )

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

            frame_detections += len(detections)

            valid_dets = []
            det_embeddings = []

            for det in detections:
                x1, y1, x2, y2 = det.astype(int)
                crop = proc_frame[y1:y2, x1:x2]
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
                crop = proc_frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                out_dir = os.path.join(cam_out_dir, f"id_{tr.id}")
                os.makedirs(out_dir, exist_ok=True)

                filename = f"{camera_name}_frame_{frame_idx:06d}.jpg"
                out_path = os.path.join(out_dir, filename)
                cv2.imwrite(out_path, crop)
                crops_saved += 1

                csv_writer.writerow(
                    [cam_name, filename, tr.id, frame_idx, round(timestamp_sec, 3)]
                )

            # Progress logging
            if frame_idx % log_interval == 0:
                progress = (frame_idx / total_frames) * 100
                logger(
                    f"  Progress: {progress:.0f}% ({frame_idx}/{total_frames}) - Active tracks: {len(tracks)}, Detections: {frame_detections}"
                )

        pbar.close()
        cap.release()

        # Per-camera summary with track breakdown
        unique_tracks = next_id
        total_tracks_all += unique_tracks
        total_crops_all += crops_saved

        logger(f"\n  ✓ {cam_name} complete:")
        logger(f"    File: {os.path.basename(video_path)}")
        logger(f"    Unique tracks: {unique_tracks}")
        logger(f"    Crops saved: {crops_saved}")
        logger(f"    Total detections: {frame_detections}")

        # Show which track IDs were created
        track_dirs = [d for d in os.listdir(cam_out_dir) if d.startswith("id_")]
        if track_dirs:
            logger(f"    Track IDs created: {', '.join(sorted(track_dirs))}")
        else:
            logger(f"    ⚠ No tracks created (no people detected)")
        logger("")

    csv_file.close()

    # Final summary
    logger(f"\n{'='*60}")
    logger(f"=== Tracking complete ===")
    logger(f"Total cameras processed: {len(video_paths)}")
    logger(f"Total tracks across all cameras: {total_tracks_all}")
    logger(f"Total crops saved: {total_crops_all}")
    logger(f"CSV saved to: {CSV_PATH}")
    logger(f"{'='*60}\n")

    return {
        "total_tracks": total_tracks_all,
        "total_crops": total_crops_all,
        "csv_path": CSV_PATH,
    }
