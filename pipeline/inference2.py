# ----------------------------------------------------------------------
# Dagster Inference Module v2
# ----------------------------------------------------------------------

import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_class_mapping(path):
    with open(path, "r") as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return idx_to_class


def load_model(num_classes, model_path):
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model


def infer(image_path, model, idx_to_class):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probs, dim=1)
    return idx_to_class[predicted_idx.item()], confidence.item()


def process_image_batch(args):
    """
    Process a batch of images in a separate process with assigned GPU.

    Args:
        args: Tuple of (image_paths, model_path, class_mapping_path, gpu_id, batch_id)

    Returns:
        List of prediction dicts
    """
    image_paths, model_path, class_mapping_path, gpu_id, batch_id = args

    # Set GPU for this process
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Import torch here to ensure it picks up the GPU setting
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load class mapping
    idx_to_class = load_class_mapping(class_mapping_path)
    num_classes = len(idx_to_class)

    # Load model in this process
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Process images in this batch
    results = []
    for img_path in image_paths:
        try:
            image = Image.open(img_path).convert("RGB")
            image = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(image)
                probs = torch.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probs, dim=1)

            person_id = idx_to_class[predicted_idx.item()]
            conf = confidence.item()

            results.append(
                {"image_path": img_path, "person_id": person_id, "confidence": conf}
            )
        except Exception as e:
            results.append(
                {
                    "image_path": img_path,
                    "person_id": None,
                    "confidence": 0.0,
                    "error": str(e),
                }
            )

    return results


def run_inference(
    image_paths,
    model_path,
    class_mapping_path,
    logger=None,
    batch_size=100,
    max_workers=4,
    num_gpus=1,
):
    """
    Run inference on a list of images in parallel across GPUs.

    Args:
        image_paths: List of image file paths
        model_path: Path to trained model (.pth)
        class_mapping_path: Path to class mapping JSON
        logger: Optional logging function (defaults to print)
        batch_size: Number of images per batch (default 100)
        max_workers: Number of parallel workers (default 4)
        num_gpus: Number of GPUs to use (default 2)

    Returns:
        List of dicts with predictions
    """
    if logger is None:
        logger = print

    logger(f"=== Starting Parallel Inference ===")
    logger(f"Model: {model_path}")
    logger(f"Class mapping: {class_mapping_path}")
    logger(f"Images to process: {len(image_paths)}")
    logger(f"Batch size: {batch_size}")
    logger(f"Workers: {max_workers} (across {num_gpus} GPUs)")

    # Load class mapping to show classes
    idx_to_class = load_class_mapping(class_mapping_path)
    logger(f"Classes: {list(idx_to_class.values())}")

    # Split images into batches
    batches = []
    for i in range(0, len(image_paths), batch_size):
        batch_images = image_paths[i : i + batch_size]
        gpu_id = (i // batch_size) % num_gpus  # Distribute batches across GPUs
        batch_id = i // batch_size
        batches.append((batch_images, model_path, class_mapping_path, gpu_id, batch_id))

    logger(f"Split into {len(batches)} batches")

    # Process batches in parallel
    all_results = []
    completed_batches = 0
    completed_images = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_batch = {
            executor.submit(process_image_batch, batch): batch[4]  # batch_id
            for batch in batches
        }

        for future in as_completed(future_to_batch):
            batch_id = future_to_batch[future]
            completed_batches += 1

            try:
                batch_results = future.result()
                all_results.extend(batch_results)
                completed_images += len(batch_results)

                # Log progress
                logger(
                    f"  [{completed_batches}/{len(batches)}] Batch {batch_id} complete: "
                    f"{len(batch_results)} images ({completed_images}/{len(image_paths)} total)"
                )

            except Exception as e:
                logger(f"  Batch {batch_id} failed: {e}")

    # Summary
    successful = sum(1 for r in all_results if r.get("person_id") is not None)
    logger(f"=== Inference Complete ===")
    logger(f"  Successful: {successful}/{len(image_paths)}")

    # Count per person
    person_counts = {}
    for r in all_results:
        pid = r.get("person_id")
        if pid:
            person_counts[pid] = person_counts.get(pid, 0) + 1

    for pid, count in sorted(person_counts.items()):
        logger(f"  Person {pid}: {count} images")

    return all_results


def aggregate_inference_results(
    inference_results, video_start_time, fps=30, gap_seconds=1.0, logger=None
):
    """
    Convert raw per-image predictions into visits per person.

    Args:
        inference_results: List of {'image_path', 'person_id', 'confidence'}
        video_start_time: datetime or ISO string of when video started
        fps: Frames per second of video
        gap_seconds: Gap threshold to split visits (default 1 second)
        logger: Optional logger

    Returns:
        Dict in format: {"people": [{"person_id": "P001", "visits": [...]}]}
    """
    if logger is None:
        logger = print

    logger(f"=== Aggregating Results ===")
    logger(f"  Total predictions: {len(inference_results)}")
    logger(f"  Video start: {video_start_time}")
    logger(f"  FPS: {fps}")
    logger(f"  Gap threshold: {gap_seconds}s")

    # Parse video start time
    if isinstance(video_start_time, str):
        video_start = datetime.fromisoformat(
            video_start_time.replace("Z", "+00:00").replace("+00:00", "")
        )
    else:
        video_start = video_start_time

    # Group by person_id and camera
    person_camera_frames = defaultdict(lambda: defaultdict(list))

    for result in inference_results:
        if result.get("person_id") is None:
            continue

        img_path = result["image_path"]
        person_id = result["person_id"]

        # Extract camera and frame from path
        # Expected format: .../camera_1/id_5/camera_1_frame_000234.jpg
        filename = Path(img_path).name

        try:
            # Parse camera_1_frame_000234.jpg
            parts = filename.replace(".jpg", "").split("_")
            camera_id = f"CAM_{parts[1].zfill(2)}"  # camera_1 -> CAM_01
            frame_num = int(parts[3])  # 000234 -> 234

            person_camera_frames[person_id][camera_id].append(
                {"frame": frame_num, "confidence": result.get("confidence", 0.0)}
            )
        except (IndexError, ValueError) as e:
            logger(f"  Warning: Could not parse filename {filename}: {e}")
            continue

    logger(f"  Found {len(person_camera_frames)} unique people")

    # Gap threshold in frames
    gap_threshold = int(fps * gap_seconds)

    # Build output
    people = []

    for person_id in sorted(
        person_camera_frames.keys(), key=lambda x: int(x) if x.isdigit() else x
    ):
        visits = []

        for camera_id in sorted(person_camera_frames[person_id].keys()):
            frame_data = person_camera_frames[person_id][camera_id]
            frames = sorted(frame_data, key=lambda x: x["frame"])

            if not frames:
                continue

            # Group consecutive frames into visits
            visit_start = frames[0]["frame"]
            visit_end = frames[0]["frame"]
            visit_confidences = [frames[0]["confidence"]]

            for frame_info in frames[1:]:
                frame = frame_info["frame"]

                if frame - visit_end <= gap_threshold:
                    # Continue current visit
                    visit_end = frame
                    visit_confidences.append(frame_info["confidence"])
                else:
                    # Save current visit, start new one
                    avg_confidence = sum(visit_confidences) / len(visit_confidences)
                    visits.append(
                        {
                            "camera_id": camera_id,
                            "timestamp_in": (
                                video_start + timedelta(seconds=visit_start / fps)
                            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "timestamp_out": (
                                video_start + timedelta(seconds=visit_end / fps)
                            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "avg_confidence": round(avg_confidence, 3),
                            "frame_count": len(visit_confidences),
                        }
                    )
                    visit_start = frame
                    visit_end = frame
                    visit_confidences = [frame_info["confidence"]]

            # Don't forget last visit
            avg_confidence = sum(visit_confidences) / len(visit_confidences)
            visits.append(
                {
                    "camera_id": camera_id,
                    "timestamp_in": (
                        video_start + timedelta(seconds=visit_start / fps)
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "timestamp_out": (
                        video_start + timedelta(seconds=visit_end / fps)
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "avg_confidence": round(avg_confidence, 3),
                    "frame_count": len(visit_confidences),
                }
            )

        # Sort visits by timestamp
        visits.sort(key=lambda x: x["timestamp_in"])

        # Format person_id as P001, P002, etc.
        formatted_person_id = f"P{str(person_id).zfill(3)}"

        people.append({"person_id": formatted_person_id, "visits": visits})

        logger(f"  {formatted_person_id}: {len(visits)} visits")

    logger(f"=== Aggregation Complete ===")

    return {"people": people}
