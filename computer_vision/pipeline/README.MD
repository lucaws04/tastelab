# Person Re-Identification Pipeline

## Overview
This pipeline provides an end-to-end solution for person re-identification across multiple video feeds. It automatically detects, tracks, and identifies individuals across different camera angles using deep learning and computer vision techniques.

## Pipeline Architecture

The system consists of four main components that work together:

### 1. **Automatic Labeling & Tracking** (`autolabel.py`)
- **Purpose**: Extracts and tracks individuals from multiple video sources
- **Key Features**:
  - YOLOv8-based person detection with configurable confidence thresholds
  - Kalman filter-based tracking for smooth trajectory prediction
  - ResNet50 feature embeddings for appearance-based re-identification
  - IOU (Intersection over Union) and cosine similarity matching
  - Automatic cropping and saving of person images organized by track ID
 

### 2. **Model Training** (`train.py`)
- **Purpose**: Trains a classification model to identify specific individuals
- **Architecture**: ResNet50 with custom classification head
- **Features**:
  - Data augmentation (random crops, flips, color jitter)
  - Train/validation split with configurable ratios
  - Learning rate scheduling
  - Best model checkpointing based on validation accuracy
- **Output**:
  - Trained model weights: `person_id_resnet50.pth`
  - Class mapping JSON: `person_id_class_mapping.json`

### 3. **Inference** (`inference.py`)
- **Purpose**: Predicts person identity from new images
- **Process**:
  - Loads trained model and class mappings
  - Applies standard preprocessing transforms
  - Returns predicted person ID

### 4. **Pipeline Orchestration** (`pipeline.py`)
- **Purpose**: Executes the complete workflow
- **Workflow**:
  1. Run tracking on all video feeds
  2. Train the identification model on tracked data
  3. Perform inference on test images

## Key Technical Details

### Tracking Parameters
- **Confidence Threshold**: 0.5 (for person detection)
- **IOU Threshold**: 0.3 (for track-detection association)
- **Similarity Threshold**: 0.5 (for appearance matching)
- **Max Track Age**: 30 frames (before track removal)
- **Aspect Ratio Filtering**: 0.3 - 3.0 (to filter invalid crops)

### Training Configuration
- **Batch Size**: 32
- **Epochs**: 15
- **Learning Rate**: 1e-4 with AdamW optimizer
- **Weight Decay**: 1e-4
- **Scheduler**: StepLR (step_size=5, gamma=0.1)
- **Train/Val Split**: 80/20

### Hardware Support
- Automatic GPU detection with CUDA
- CPU fallback if GPU unavailable

## Installation

```bash
pip install torch torchvision opencv-python ultralytics filterpy numpy pillow tqdm
```

## Usage

### Basic Pipeline Execution

```python
# Define video paths
VIDEO_PATHS = [
    "path/to/video1.mp4",
    "path/to/video2.mp4",
    "path/to/video3.mp4",
    "path/to/video4.mp4"
]

# Run the complete pipeline
import pipeline

# This will:
# 1. Track all persons across videos
# 2. Train identification model
# 3. Run inference on test images
```

### Individual Component Usage

#### Track Only
```python
import autolabel

VIDEO_PATHS = ["video1.mp4", "video2.mp4"]
autolabel.run_tracking(VIDEO_PATHS)
```

#### Train Only
```python
import train

DATASET_ROOT = "path/to/dataset"
SUBFOLDERS = ["camera_1", "camera_2"]
train.run_training(DATASET_ROOT, SUBFOLDERS)
```

#### Inference Only
```python
import inference

# Load model
idx_to_class = inference.load_class_mapping()
model = inference.load_model(num_classes=len(idx_to_class))

# Predict
predicted_id = inference.infer("test_image.jpg", model, idx_to_class)
print("Predicted ID:", predicted_id)
```

## Output Structure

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

- **PyTorch** & **torchvision** - Deep learning framework
- **OpenCV** (cv2) - Video processing and image operations
- **Ultralytics** - YOLOv8 object detection
- **filterpy** - Kalman filtering for tracking
- **NumPy** - Numerical operations
- **PIL** (Pillow) - Image loading
- **tqdm** - Progress bars

## Customization Options

### In `autolabel.py`
- **`OUTPUT_DIR`**: Change output directory location
- **`YOLO_MODEL`**: Select different YOLO models (yolov8n, yolov8s, yolov8m, etc.)
- **`CONFIDENCE`**: Adjust detection confidence threshold
- **`IOU_THRESHOLD`**: Modify track-detection association strictness
- **`SIMILARITY_THRESHOLD`**: Adjust appearance matching sensitivity
- **`MAX_AGE`**: Change how long tracks persist without updates
- **`CROP_CAMERAS`**: Set which cameras should use partial frame cropping
- **`MIN_ASPECT` / `MAX_ASPECT`**: Filter detections by aspect ratio

### In `train.py`
- **`BATCH_SIZE`**: Adjust based on GPU memory
- **`EPOCHS`**: Increase for better convergence
- **`LR`**: Modify learning rate
- **`USE_PERCENT_OF_DATA`**: Use subset of data for faster experimentation
- **`TRAIN_SPLIT`**: Change train/validation ratio

## How It Works

### Tracking Process
1. **Detection**: YOLO detects persons in each frame
2. **Feature Extraction**: ResNet50 extracts appearance features from each detection
3. **Prediction**: Kalman filters predict track positions
4. **Association**: Detections matched to tracks using IOU and cosine similarity
5. **Update**: Matched tracks updated; unmatched detections create new tracks
6. **Pruning**: Old tracks removed after `MAX_AGE` frames without updates

### Training Process
1. **Data Loading**: Reads tracked images organized by person ID
2. **Augmentation**: Applies random transforms to training data
3. **Training Loop**: Fine-tunes ResNet50 with cross-entropy loss
4. **Validation**: Evaluates on held-out data each epoch
5. **Checkpointing**: Saves best model based on validation accuracy

### Inference Process
1. **Preprocessing**: Resizes and normalizes input image
2. **Forward Pass**: Runs through trained model
3. **Classification**: Returns person ID with highest confidence

## Limitations & Considerations

- **Camera-specific tracking**: Tracks are independent per camera; cross-camera re-identification requires the trained model
- **Video quality dependency**: Performance heavily depends on video resolution and lighting conditions because of tuning on fixed environment
- **Occlusion handling**: Partial occlusions may cause track fragmentation
- **Training requirements**: Needs sufficient images per person (recommended: 50+ per ID)
- **Computational requirements**: GPU strongly recommended for real-time processing
- **Track ID consistency**: Track IDs from autolabeling may need manual review before training

## Performance Tips

- Use GPU for 10-20x speedup
- Reduce `CONFIDENCE` threshold if missing detections
- Increase `IOU_THRESHOLD` if too many false associations
- Lower `BATCH_SIZE` if running out of GPU memory
- Use `USE_PERCENT_OF_DATA < 1.0` for quick testing

## Troubleshooting

**Issue**: No detections found
- **Solution**: Lower `CONFIDENCE` threshold or check video format

**Issue**: Too many track switches
- **Solution**: Increase `SIMILARITY_THRESHOLD` or adjust `IOU_THRESHOLD`

**Issue**: Out of memory
- **Solution**: Reduce `BATCH_SIZE` or use CPU (`FORCE_CPU = True`)

**Issue**: Poor training accuracy
- **Solution**: Collect more images per person, increase `EPOCHS`, or clean mislabeled data

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.


## Citation

If you use this pipeline in your research, please cite:

Joey van Angelen. (2026). Automatic data collection pipeline for the Tastelab. GitHub. https://github.com/BredaUniversityADSAI/2025-26ab-fai3-specialisation-project-team-tastelab.git


## Contact

Joey van Angelen 
