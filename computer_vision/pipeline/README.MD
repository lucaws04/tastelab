# Person re-identification pipeline

This pipeline detects, tracks and identifies people in recordings from several cameras. It uses deep learning for detection and appearance features, and a classifier that learns to recognise each participant.

## How it fits together

The pipeline has four parts.

### 1. Tracking and crops (`autolabel.py`)

`run_tracking(video_paths)` follows every person in each video and saves crops of them:

- YOLOv8 detects people above a confidence threshold;
- a Kalman filter predicts where each track moves next;
- ResNet50 embeddings describe what a person looks like;
- detections are matched to tracks with IOU and cosine similarity;
- the crops are saved per camera and per track ID.

### 2. Training (`train.py`)

`run_training(DATASET_ROOT, SUBFOLDERS)` trains a ResNet50 with a new classification head to recognise each participant. It uses data augmentation (random crops, flips and colour jitter) on the training set, an 80/20 train/validation split, a learning rate schedule, and keeps the model with the best validation accuracy. It writes:

- `person_id_resnet50.pth`: the trained weights
- `person_id_class_mapping.json`: the mapping from class index to person ID

### 3. Inference (`inference.py`)

Loads the trained model and the class mapping, preprocesses an image and returns the predicted person ID.

### 4. Running everything (`pipeline.py`)

A script that runs tracking, training and inference on a test image in one go.

## Settings

Tracking (in `run_tracking()`):

| Setting | Value |
|---|---|
| Detection confidence threshold | 0.5 |
| IOU threshold for matching | 0.3 |
| Similarity threshold for appearance matching | 0.5 |
| Maximum track age before removal | 30 frames |
| Allowed aspect ratio of a crop | 0.3 to 3.0 |

Training (in `run_training()`):

| Setting | Value |
|---|---|
| Batch size | 32 |
| Epochs | 15 |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Scheduler | StepLR (step size 5, gamma 0.1) |
| Train/validation split | 80/20 |

The code uses the GPU when CUDA is available and falls back to the CPU otherwise.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Full run

`pipeline.py` reads its settings from the constants at the top of the file. Set `VIDEO_PATHS`, `DATASET_ROOT`, `SUBFOLDERS` and `TEST_IMAGE` to your own files, then run:

```bash
python pipeline.py
```

Training needs labeled data. Tracking saves crops per track (`camera_1/id_0/`, `camera_1/id_1/` and so on), but one person can get several track IDs. Before you train, sort the crops into one folder per person with a numeric name, because `train.py` only reads folders whose name is a number:

```
<DATASET_ROOT>/
└── <subfolder>/          # one of the names in SUBFOLDERS
    ├── 1/                # all crops of person 1
    ├── 2/
    └── ...
```

### Separate steps

Tracking only:

```python
import autolabel

VIDEO_PATHS = ["video1.mp4", "video2.mp4"]
autolabel.run_tracking(VIDEO_PATHS)
```

Training only:

```python
import train

DATASET_ROOT = "path/to/dataset"
SUBFOLDERS = ["camera_1", "camera_2"]
train.run_training(DATASET_ROOT, SUBFOLDERS)
```

Inference only:

```python
import inference

idx_to_class = inference.load_class_mapping()
model = inference.load_model(num_classes=len(idx_to_class))
predicted_id = inference.infer("test_image.jpg", model, idx_to_class)
print("Predicted ID:", predicted_id)
```

## Output

```
Total_Output2/
├── camera_1/
│   ├── id_0/
│   │   ├── camera_1_frame_000001.jpg
│   │   ├── camera_1_frame_000015.jpg
│   │   └── ...
│   ├── id_1/
│   └── ...
├── camera_2/
│   ├── id_0/
│   └── ...
├── combined_captures.csv
└── ...

person_id_resnet50.pth
person_id_class_mapping.json
```

## Dependencies

- PyTorch and torchvision for the models
- OpenCV for reading videos and processing images
- Ultralytics for YOLOv8 detection
- filterpy for the Kalman filter
- NumPy, Pillow and tqdm

## Changing settings

The settings are local constants at the top of `run_tracking()` in `autolabel.py` and `run_training()` in `train.py`. Edit them there.

In `run_tracking()`:
- `OUTPUT_DIR`: output folder
- `YOLO_MODEL`: YOLO model (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt` and so on)
- `CONFIDENCE`: detection threshold
- `IOU_THRESHOLD`: how strictly detections are matched to tracks
- `SIMILARITY_THRESHOLD`: how similar two appearances must be to count as the same person
- `MAX_AGE`: how many frames a track survives without a match
- `CROP_CAMERAS`: cameras for which only part of the frame is used
- `MIN_ASPECT` / `MAX_ASPECT`: allowed aspect ratio of a crop
- `FORCE_CPU`: run on the CPU even when a GPU is available

In `run_training()`:
- `BATCH_SIZE`: lower it if the GPU runs out of memory
- `EPOCHS`: number of training epochs
- `LR`: learning rate
- `USE_PERCENT_OF_DATA`: use part of the data for quick experiments
- `TRAIN_SPLIT`: share of the data used for training

## How it works

Tracking:
1. YOLO detects the people in each frame.
2. ResNet50 extracts appearance features for each detection.
3. Kalman filters predict the position of each track.
4. Detections are matched to tracks with IOU and cosine similarity.
5. Matched tracks are updated, and unmatched detections start new tracks.
6. Tracks without a match for `MAX_AGE` frames are removed.

Training:
1. The images are read from the numbered person folders.
2. Random transformations are applied to the training images.
3. ResNet50 is fine-tuned with cross-entropy loss.
4. After every epoch the model is evaluated on the validation set.
5. The model with the best validation accuracy is saved.

Inference:
1. The input image is resized and normalised.
2. The model runs on it.
3. The person ID with the highest score is returned.

## Limitations

- Tracks are separate per camera. Recognising a person across cameras needs the trained model.
- The results depend a lot on video quality and lighting, because the settings were tuned for one room.
- When someone is partly hidden, a track can break into pieces.
- Training needs enough images per person (about 50 or more).
- A GPU is strongly recommended.
- Track IDs from tracking need a manual check before training (see [Usage](#usage)).

## Performance tips

- A GPU is roughly 10 to 20 times faster.
- Lower `CONFIDENCE` if people are missed.
- Raise `IOU_THRESHOLD` if tracks get mixed up too often.
- Lower `BATCH_SIZE` if you run out of GPU memory.
- Set `USE_PERCENT_OF_DATA` below 1.0 for quick tests.

## Troubleshooting

- No detections: lower `CONFIDENCE` or check the video format.
- Too many track switches: raise `SIMILARITY_THRESHOLD` or adjust `IOU_THRESHOLD`.
- Out of memory: lower `BATCH_SIZE` or set `FORCE_CPU = True`.
- Low training accuracy: collect more images per person, train for more epochs or clean up wrong labels.
- "No valid images found": check that the person folders have numeric names (see [Usage](#usage)).

## License

MIT, see [LICENSE](LICENSE).

## Citation

If you use this pipeline in your research, please cite:

Joey van Angelen (2026). Automatic data collection pipeline for the TasteLab. Developed in the BUas team repository (private); this copy is part of https://github.com/lucaws04/tastelab.

## Contact

Joey van Angelen
