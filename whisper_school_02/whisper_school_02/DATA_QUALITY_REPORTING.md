# Data Quality Reporting

---

## Overview

This report documents data quality metrics, monitoring recommendations, and technical specifications for the Whisper School 2.0 multi-modal processing pipeline.

Note: the computer vision sections describe the code in [`../../computer_vision/pipeline/`](../../computer_vision/pipeline/), not code in this folder.

### Processing Pipeline Overview

| Processing Stage | Data Output | Quality Concerns |
|-----------------|-------------|------------------|
| **Speech-to-Text** | Word-level transcriptions with timestamps | Accuracy, missing, hallucination |
| **Speaker Diarization** | Speaker labels per word (SPEAKER_00, SPEAKER_01, etc.) | Assignment, confidence |
| **User ID Detection** | Speaker cluster assignments via K-means | Stability, count |
| **Computer Vision - Person Detection** | YOLOv8 person detections with bounding boxes | Precision, recall, FPR |
| **Computer Vision - Tracking** | Kalman filter-based tracks with track IDs | Continuity, ID switches |
| **Computer Vision - Re-Identification** | ResNet50 feature embeddings for person matching | Matching, cross-camera |
| **Computer Vision - Person Classification** | Trained ResNet50 model predictions (person_id_resnet50.pth) | Accuracy, generalization |
| **Multi-Modal Integration** | Synchronized audio speaker labels + visual person IDs | Sync, matching |

### Data Flow

```
Input Files (MP4, MP3, WAV, etc.)
    ↓
[Audio Processing]
    ├─→ Extract Audio (if video)
    ├─→ Convert to WAV 16kHz mono
    ├─→ Enhance Audio
    ├─→ Transcribe (Faster-Whisper)
    ├─→ Extract Word Chunks
    ├─→ Speaker Diarization (Titanet)
    └─→ Output: JSON, TXT, SRT, VTT

[Video Processing - Computer Vision]
    ├─→ Load Video Frames
    ├─→ Person Detection (YOLOv8)
    ├─→ Tracking (Kalman Filter)
    ├─→ Re-Identification (ResNet50)
    ├─→ Save Person Crops (JPG)
    └─→ Output: CSV metadata, JPG crops

[Training]
    ├─→ Load Person Crops
    ├─→ Train ResNet50 Classifier
    └─→ Output: person_id_resnet50.pth, person_id_class_mapping.json

[Inference]
    ├─→ Load Trained Model
    ├─→ Predict Person ID
    └─→ Output: person_id string
```

---

## File Formats & Processing

### Input Files

| Format | Extension | Usage | Processing |
|--------|-----------|-------|------------|
| **Video** | `.mp4`, `.mov`, `.mkv`, `.webm` | Multi-modal processing (audio + video) | Audio extracted via FFmpeg (`-vn -acodec libmp3lame -q:a 2`), video processed separately for CV |
| **Audio** | `.mp3`, `.m4a`, `.wav`, `.flac` | Audio-only processing | Direct audio processing, converted to WAV 16kHz mono |
| **YouTube** | URL (`http://`, `https://`) | Remote audio source | Downloaded via `yt-dlp`, converted to MP3, then processed as audio |
| **Image** | `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp` | Person classification training/inference | Resized to 256×128 (Re-ID) or 224×224 (Classification), ImageNet normalized |

### Audio Processing Pipeline

| Step | Input | Output | Tool | Description |
|------|-------|--------|------|-------------|
| **1. Extract** | `.mp4`, `.mov`, `.mkv`, `.webm` | `.mp3` | FFmpeg | Extract audio track from video (`-vn` = no video, `-acodec libmp3lame` = MP3 codec) |
| **2. Convert** | `.mp3`, `.m4a`, `.wav`, `.flac` | `.temp.wav` | FFmpeg | Convert to WAV 16kHz mono (`-ar 16000 -ac 1`) |
| **3. Enhance** | `.temp.wav` | `.16kmono.wav` | FFmpeg | Apply audio enhancement filters (noise reduction, normalization) |
| **4. Transcribe** | `.16kmono.wav` | Words with timestamps | Faster-Whisper | Generate word-level transcriptions with millisecond precision |
| **5. Chunk** | `.16kmono.wav` + word timestamps | `word_00001.wav`, `word_00002.wav`, ... | FFmpeg | Extract individual word chunks (word + 0.5s padding) for diarization |
| **6. Embed** | `word_XXXXX.wav` | 512-dim float32 vector | NeMo Titanet | Extract speaker embedding per word chunk |
| **7. Cluster** | 512-dim embeddings | SPEAKER_00, SPEAKER_01, ... | K-Means | Assign speaker labels to words |

### Video Processing Pipeline (Computer Vision)

| Step | Input | Output | Tool | Description |
|------|-------|--------|------|-------------|
| **1. Load** | `.mp4`, `.avi`, `.mov`, `.mkv` | Frames (BGR arrays) | OpenCV (`cv2.VideoCapture`) | Read video frames sequentially |
| **2. Detect** | Frame (BGR array) | Bounding boxes [x1,y1,x2,y2] | YOLOv8n | Detect persons (class 0) with confidence ≥0.5 |
| **3. Track** | Bounding boxes | Track IDs (id_0, id_1, ...) | Kalman Filter | Maintain track continuity across frames |
| **4. Crop** | Frame + bounding box | Person crop [H,W,3] | NumPy slicing | Extract person image crop |
| **5. Re-ID** | Person crop | 2048-dim embedding | ResNet50 | Extract appearance features for matching |
| **6. Save** | Person crop | `camera_X/id_Y/camera_X_frame_ZZZZZZ.jpg` | OpenCV (`cv2.imwrite`) | Save person crops organized by camera and track ID |
| **7. Metadata** | Detection data | `combined_captures.csv` | CSV writer | Record camera, image_name, track_id, frame, timestamp_sec |

### Output Files

#### Audio Processing Outputs

| Format | Extension | Location | Content | Usage |
|--------|-----------|----------|---------|-------|
| **JSON** | `.json` | `transcripts/` | Full transcript with segments, timestamps, speakers, confidence | Programmatic access, data analysis |
| **TXT** | `.txt` | `transcripts/` | Readable text with timestamps `[hh:mm:ss.mmm]` and speaker labels | Human-readable transcript |
| **SRT** | `.srt` | `transcripts/` | Subtitle format for video players | Video subtitles, media players |
| **VTT** | `.vtt` | `transcripts/` | WebVTT format for web players | Web video players, HTML5 video |
| **Summary** | `_summary.txt`, `_summary.md` | `summaries/` | BART-generated summary of transcript | Quick overview, documentation |
| **Dashboard** | `_dashboard.json` | `dashboard/` | Combined transcript + summary | Complete data package |

#### Computer Vision Outputs

| Format | Extension | Location | Content | Usage |
|--------|-----------|----------|---------|-------|
| **Person Crops** | `.jpg` | `Total_Output2/camera_X/id_Y/` | Person image crops organized by camera and track ID | Training data, person identification |
| **CSV Metadata** | `.csv` | `Total_Output2/` | `combined_captures.csv` with columns: camera, image_name, track_id, frame, timestamp_sec | Track metadata, analysis |
| **Model Weights** | `.pth` | Root directory | `person_id_resnet50.pth` - Trained ResNet50 model state dict | Person classification inference |
| **Class Mapping** | `.json` | Root directory | `person_id_class_mapping.json` - Person ID to class index mapping | Model inference, label lookup |

### File Format Details

#### JSON Transcript Format
```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 1.12,
      "text": "I said, hey dude...",
      "speaker": "SPEAKER_00",
      "speaker_conf": 0.507
    }
  ]
}
```

**Fields:**
- `start`: Start time in seconds (float, millisecond precision)
- `end`: End time in seconds (float, millisecond precision)
- `text`: Transcribed text (string, with punctuation)
- `speaker`: Speaker label (string, e.g., "SPEAKER_00", "SPEAKER_01")
- `speaker_conf`: Speaker confidence score (float, 0.0-1.0, or null if diarization disabled)

#### CSV Metadata Format
```csv
camera,image_name,track_id,frame,timestamp_sec
camera_1,camera_1_frame_000001.jpg,0,1,0.033
camera_1,camera_1_frame_000002.jpg,0,2,0.067
```

**Columns:**
- `camera`: Camera identifier (string, e.g., "camera_1")
- `image_name`: Saved image filename (string)
- `track_id`: Track ID (integer, e.g., 0, 1, 2, ...)
- `frame`: Frame number (integer, 1-indexed)
- `timestamp_sec`: Timestamp in seconds (float, frame_number / fps)

#### Class Mapping JSON Format
```json
{
  "person_001": 0,
  "person_002": 1,
  "person_003": 2
}
```

**Structure:** `{person_id: class_index}` where class_index is 0-indexed for model training/inference.

---

## Technical Specifications

### Speech-to-Text Pipeline

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Model** | Faster-Whisper (Whisper implementation) | Efficient CTranslate2-based Whisper implementation for transcription |
| **Output** | Words with {text, start, end} timestamps | Millisecond precision word-level transcriptions |
| **Format** | WAV (16kHz mono) | Audio must be converted to WAV format at 16kHz sample rate, mono channel |
| **Features** | Punctuation and capitalization | No separate restoration needed - Whisper provides automatically |
| **Precision** | Millisecond-level | Word boundary accuracy to millisecond level |
| **Processing** | Per VAD speech segment, on CPU | Whisper large-v3 with int8 quantization (`device="cpu"`); the GPU is not used |

### Speaker Diarization Pipeline

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Model** | NVIDIA NeMo EncDecSpeakerLabelModel (Titanet) | Pre-trained speaker verification model for extracting embeddings |
| **Embedding** | 512-dim float32 vector per word | Each word chunk produces 512-dimensional embedding |
| **Input** | Audio chunk (word + 0.5s padding, WAV 16kHz mono) | Each word extracted with 0.5s padding before and after |
| **Clustering** | K-Means (Lloyd algorithm, K-means++ init) | Smart initialization to find speaker clusters |
| **n_init** | 200 | Random initializations |
| **max_iter** | 1000 | Maximum iterations |
| **tol** | 1e-6 | Convergence tolerance |
| **Normalization** | L2 | Embeddings normalized to unit length |
| **Seeds** | [42, 123, 456, 789, 999] | Tried in order; the first seed giving exactly K clusters is used (normally 42) |
| **Processing** | Sequential per word (CPU-only, no batching) | Words processed one at a time sequentially |
| **Speed** | ~0.5-2s/word (CPU), ~0.1-0.5s/word (GPU, not implemented) | Processing time per word embedding |
| **Memory** | ~2-4GB RAM (CPU), ~4-8GB VRAM (GPU) | Memory requirements for model and processing |

### User ID Detection Pipeline

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Algorithm** | K-Means clustering | Clusters 512-dim Titanet embeddings to assign speaker IDs |
| **Configuration** | Fixed K (user-specified, required) | User must specify exact number of speakers, auto-detection not reliable |
| **Initialization** | K-means++ | Smart initialization - cluster centers chosen to be far apart |
| **Runs** | Up to 5 random seeds [42, 123, 456, 789, 999] | Seeds tried in order until one gives exactly K clusters (normally only seed 42 runs) |
| **Selection** | First seed giving K clusters | Within that run, KMeans keeps the best of its 200 initializations by inertia (lowest within-cluster sum of squares) |
| **Normalization** | L2 (Euclidean norm) | Embeddings normalized to unit length before clustering |
| **Assignment** | Nearest cluster center (Euclidean distance) | Each word assigned to nearest cluster center |
| **Output** | SPEAKER_00, SPEAKER_01, ..., SPEAKER_K-1 | Each word receives a speaker label from SPEAKER_00 to SPEAKER_K-1 |
| **Auto-detection** | Not accurate (reserved for future) | Automatic speaker count detection (silhouette score, K=2-6) is implemented but not reliable |

---

## 1. Availability

### Metrics

| Component | Metric | Description |
|-----------|--------|-------------|
| **Audio** | (Processed/Total) × 100% | Percentage of audio files successfully processed without errors |
| **Video** | (Processed/Total) × 100% | Percentage of video files successfully processed without errors |
| **Models** | Load success rate | Faster-Whisper, NeMo Titanet, BART-large-CNN-SAMSum, YOLOv8n, ResNet50 |
| **Uptime** | Pipeline availability | System availability for processing operations (CPU/GPU/memory) |
| **Dependencies** | Import success rate | torch, torchaudio, nemo_toolkit[asr], faster-whisper, ultralytics, filterpy, opencv-python |
| **Cameras** | Stream availability | 6 IP camera feeds must be accessible and streaming |
| **Audio interface** | Hardware connection | Focusrite Scarlett 2i2 3rd Gen (XLR microphone) must be connected |

**Target:** >95%

### KPI
```
Availability = (Successful Processing Runs / Total Processing Attempts) × 100%
Target: >95% availability
```

**Monitoring Recommendations:**
- Implement health checks before processing (verify file existence, model availability)
- Track model load times and failures
- Monitor system resources (RAM, disk space, GPU memory)
- Log dependency import errors with clear error messages
- Set up alerts for repeated model loading failures

### Common Issues

| Category | Issue | Impact |
|----------|-------|--------|
| **Audio** | Missing files; corrupted audio files; unsupported formats | Processing fails |
| **Video** | Missing video files; corrupted videos; unsupported formats | CV pipeline fails |
| **Models** | NeMo Titanet not found/corrupted; Faster-Whisper download failures; YOLOv8/ResNet50 loading failures; CUDA/GPU issues | Pipeline cannot start |
| **Dependencies** | Missing torchaudio, nemo_toolkit[asr], faster-whisper, ultralytics, filterpy, opencv-python | Import errors |
| **Resources** | Insufficient RAM (<8GB); GPU OOM; Disk space insufficient; 6 IP cameras overhead | Processing failures |

---

## 2. Consistency

### Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Speaker labels** | Consistency across runs - Same speakers receive same labels | >90% agreement |
| **Transcription** | WER across runs - Word Error Rate stability | Stable across runs |
| **Confidence** | Variance across runs - Confidence scores stability | Low variance |
| **Cluster** | Stability across initializations - K-means assignments | Stable despite random init |

**Target:** >90%

### KPI
```
Consistency = (Words with Same Speaker Label Across Runs / Total Words) × 100%
Target: >90% consistency for same audio file processed multiple times
```

**Monitoring Recommendations:**
- Run consistency tests: Process same audio file multiple times, compare outputs
- Track speaker label stability: Measure percentage of words with same speaker label across runs
- Monitor confidence score distributions: Flag runs with unusually low average confidence
- Validate cluster stability: Compare K-means results across different random seeds
- Document expected variance: Set thresholds for acceptable consistency (e.g., >90% speaker label agreement)

---

## 3. Timeliness

### Metrics
- **Latency**: Input→output - Time from audio/video input to final transcript/output generation
- **Freshness**: Age - How recent is the most recently processed data
- **Stage**: Per stage - Processing time for each pipeline stage (transcription, diarization, CV, etc.)
- **Throughput**: Files/hour - Number of files that can be processed per hour

### Processing Times

| Stage | Time | Notes |
|-------|------|-------|
| **Transcription** | ~30-60s | 5min audio, Faster-Whisper |
| **Diarization** | ~145-580s | 289 words × 0.5-2s/word, CPU sequential |
| **Segment building** | <1s | Grouping words into segments |
| **Total** | ~3-10min | 5min audio + diarization |

**Segment conditions**: Speaker change, gap >0.3s, duration >2.0s, word count >8

### Delays

| Component | CPU | GPU | Notes |
|-----------|-----|-----|-------|
| **Diarization** | ~0.5-2s/word | ~0.1-0.5s/word (not implemented) | Sequential extraction, no batching |
| **VAD chunking** | 3.0s/<30s, 4.0s/30-120s, 6.0s/>120s | Same | 35% overlap, FFmpeg silencedetect (min_silence=0.3s, threshold=-35dB) |
| **YOLOv8** | ~0.1-0.5s/frame | ~0.01-0.05s/frame | Depends on resolution |
| **Kalman** | ~0.01s/frame | ~0.01s/frame | Minimal overhead |
| **ResNet50 Re-ID** | ~0.05-0.2s/crop | ~0.01-0.05s/crop | Per person crop |
| **ResNet50 Classification** | ~0.05-0.2s/img | ~0.01-0.05s/img | Per image |
| **Training** | ~5-10h | ~1-3h | 1000 images, 15 epochs, bs=32 |
| **Model load** | Minutes (Whisper/Titanet/BART), ~10-30s (YOLOv8), ~1-2s (ResNet50) | Same | Caching speeds subsequent runs |
| **Audio preprocessing** | ~5-10s (enhancement), ~1-2s (conversion) | Same | WAV 16kHz mono conversion |
| **Video preprocessing** | ~0.01-0.05s/frame, ~0.01-0.02s/crop | Same | 6 camera sync overhead |
| **Multi-camera** | 6× delay (sequential) | 6× delay (sequential) | Sequential processing, no parallelization |

### KPI
```
Timeliness = (Files Processed Within SLA / Total Files) × 100%
SLA: Processing time < audio_duration × 1.2 (20% overhead)
Target: >90% of files meet SLA
```

**Monitoring Recommendations:**
- Track processing time per stage: Transcription, embedding extraction, clustering, output generation
- Monitor latency percentiles: P50, P95, P99 processing times
- Set SLA targets: <5 minutes for 5-minute audio file (including speaker diarization)
- Alert on slow processing: Flag runs exceeding expected time by >2×
- Track model load times: Monitor first-time vs cached model load performance

---

## 4. Validity

### Rules
- **Format**: WAV (16kHz mono), MP3, MP4, M4A - Supported audio/video file formats
- **Speaker count**: User-specified K matches actual speakers (fixed K required, auto-detect not accurate) - Number of speakers specified must match actual number of speakers in audio
- **Timestamps**: All word timestamps non-negative, sequential, within audio duration (millisecond precision) - Word timestamps must be valid and ordered
- **Output**: JSON (segments), TXT, SRT, VTT files conform to expected schemas - Output files must match expected format specifications
- **Embeddings**: 512-dim float32 vectors (L2 normalized) - Speaker embeddings must be valid 512-dimensional normalized vectors
- **Clustering**: K in range [1, 10] (typical: 2-4 speakers) - Number of clusters must be within valid range

- Audio: Unsupported/corrupted files; no audio track
- Video: Unsupported/corrupted videos; no detections; Invalid frame rates or resolutions
- Speaker count: K mismatch; auto-detection incorrect; default K=1 (single speaker; no diarization)
- Detection params: Thresholds outside [0,1]: confidence (0.5), IOU (0.3), similarity (0.5); Max age ≤0 (default 30); aspect invalid (default 0.3-3.0)
- Track IDs: IDs: not sequential, duplicates, out of range
- Classification: Predictions out of range; missing mapping/model files; Insufficient training data (<50 images per person ID)
- Timestamps: Timestamps: negative, non-sequential, exceed duration; Missing timestamps; video↔audio misalignment
- Output: Format errors: JSON (missing fields), SRT (invalid format), VTT (missing header); CV output: missing CSV, invalid structure
- **Labels**: Labels: out of range, missing, invalid confidence

### KPI
```
Validity Score = (Valid Records / Total Records) × 100%
Target: >98% validity (allow for edge cases)
```

**Monitoring Recommendations:**
- Validate input files: Check format, duration, sample rate before processing
- Validate speaker count: Warn if user-specified K seems incorrect (e.g., K=1 for multi-speaker audio)
- Validate timestamps: Check all timestamps are non-negative, sequential, within audio duration
- Validate output formats: Schema validation for JSON, format validation for SRT/VTT
- Track validation failures: Log and report files that fail validation checks

### Validation Rules

| Rule | Constraint | Description |
|------|------------|-------------|
| **Audio Format** | WAV, MP3, MP4, M4A, FLAC, or YouTube URL | Supported audio formats |
| **Video Format** | MP4, AVI, MOV, MKV, or supported OpenCV format | Supported video formats |
| **Speaker Count** | Positive integer (1-12), or None for single speaker | Valid speaker count range |
| **Detection Parameters** | Confidence, IOU, similarity thresholds in [0.0, 1.0] | Valid threshold ranges |
| **Track IDs** | Sequential (id_0, id_1, id_2, ...) within each camera feed | Sequential track IDs per camera |
| **Person Classification** | Person IDs must exist in class mapping JSON file | Valid class mapping |
| **Timestamps** | `0 ≤ start < end ≤ audio_duration` or `0 ≤ frame_number ≤ total_frames` | Valid timestamp ranges |
| **Speaker Labels** | Pattern `SPEAKER_\d{2}` and in range [00, K-1] | Valid speaker label format |
| **Confidence Scores** | In [0.0, 1.0] range or null | Valid confidence score range |
| **Multi-Modal Sync** | Audio and video timestamps within ±0.5s tolerance | Synchronization tolerance |

---

## 5. Computer Vision Pipeline

### 5.1 Detection & Tracking

#### Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Model** | YOLOv8n (yolov8n.pt) | YOLOv8 nano variant, smallest and fastest model |
| **Confidence** | 0.5 (CONFIDENCE) | Minimum confidence threshold, detections below 0.5 filtered |
| **Device** | GPU/CPU auto (FORCE_CPU=False) | Automatically uses GPU if available, falls back to CPU |
| **Class** | 0 (person only, box.cls == 0) | Only person class detections kept, all other classes filtered |
| **Validation** | Filter NaN, zero/negative dimensions (x2 > x1, y2 > y1) | Invalid bounding boxes removed |
| **Format** | xyxy [x1,y1,x2,y2] | Pixel coordinates, top-left and bottom-right corner format |

#### Kalman Filter Tracking

| Parameter | Value | Description |
|-----------|-------|-------------|
| **State** | 8D [x,y,w,h,vx,vy,vw,vh] | Position (x,y), size (w,h), and their velocities |
| **Measurement** | 4D [x,y,w,h] | Observed bounding box center and dimensions from YOLOv8 |
| **F** | 8×8 constant velocity model | State transition matrix assuming constant velocity motion |
| **H** | 4×8 identity matrix | Measurement matrix extracting position and size from state |
| **Q** | 0.01 (process noise multiplier) | Process noise covariance, controls prediction trust |
| **R** | 1.0 (measurement noise multiplier) | Measurement noise covariance, controls YOLOv8 uncertainty |
| **P** | 10.0 (initial covariance multiplier) | Initial state covariance, high uncertainty for new tracks |
| **MAX_AGE** | 30 frames | Tracks removed after 30 frames without update |
| **Update** | kf.update(xywh.reshape((4,1))) | Update step when detection matches track |
| **Predict** | kf.predict() | Prediction step to estimate track position in next frame |

#### ResNet50 Re-Identification

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Model** | ResNet50 (fc→Identity, ImageNet pretrained) | Feature extraction model |
| **Input** | BGR crop [H,W,3] → RGB → PIL → Resize(256,128) → [3,256,128] | Image preprocessing pipeline |
| **Normalize** | mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] | ImageNet normalization statistics |
| **Forward** | ResNet50([1,3,256,128]) → [1,2048] | Global average pooling |
| **L2 Normalization** | embedding/(||embedding||+1e-6) | Unit length normalization |
| **Output** | [2048] float32 numpy array | Feature embedding |
| **Memory** | ~8KB per embedding | 2048 floats × 4 bytes |

#### Track-Detection Association

| Parameter | Value | Description |
|-----------|-------|-------------|
| **IOU Threshold** | 0.3 (IOU_THRESHOLD) | First stage: Intersection over Union threshold for initial track-detection matching |
| **Similarity Threshold** | 0.5 (SIMILARITY_THRESHOLD) | Second stage: Cosine similarity threshold for appearance-based matching |
| **Strategy** | Predict all tracks → IOU match → similarity check → update/new | Two-stage matching: location (IOU) then appearance (cosine similarity) |
| **Matching Logic** | For each detection, find best IOU match, if IOU≥0.3 check similarity≥0.5 | Detection matched to track with highest IOU, then verified by appearance |
| **IOU Formula** | interArea / (boxAArea + boxBArea - interArea) | Intersection area divided by union area |
| **Cosine Similarity** | (a_norm · b_norm) / (||a_norm|| * ||b_norm||) | Dot product of normalized embeddings divided by product of norms |

#### Output Storage

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Aspect Filter** | [0.3,3.0] (MIN_ASPECT, MAX_ASPECT) | Person crops filtered by width/height ratio to remove invalid detections |
| **Output Path** | `Total_Output2/camera_X/id_Y/camera_X_frame_ZZZZZZ.jpg` | Person crops saved in directory structure organized by camera and track ID |
| **CSV Format** | `combined_captures.csv` | Columns: camera:str, image_name:str, track_id:int, frame:int, timestamp_sec:float |
| **CSV Content** | Metadata tracking | All person detections with camera, track ID, frame number, and timestamp |
| **Crop Cameras** | Cameras 1,3 (2/3 width, CROP_CAMERAS={1,3}) | Cameras 1 and 3 use only left 2/3 of frame width (proc_w = width * 2/3) |
| **Validation** | Check crop.size == 0 | Empty crops are skipped to avoid processing errors |

### 5.2 Model Training

#### Model Architecture

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Base** | ResNet50 (ResNet50_Weights.IMAGENET1K_V2) | ImageNet pretrained backbone |
| **Head** | nn.Linear(2048, num_classes) | Replaces model.fc, custom classification head |
| **Classes** | Auto-detected | From numeric directory names in DATASET_ROOT/SUBFOLDER/ |
| **fc.in_features** | 2048 | ResNet50 feature dimension |

#### Training Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Batch** | 32 (BATCH_SIZE) | Batch size for training |
| **Epochs** | 15 (EPOCHS) | Total training epochs |
| **LR** | 1e-4 (LR parameter) | Initial learning rate |
| **Optimizer** | AdamW | weight_decay=1e-4, β1=0.9, β2=0.999, ε=1e-8 |
| **Scheduler** | StepLR | step_size=5, gamma=0.1, reduces LR by 10× every 5 epochs |
| **Loss** | CrossEntropyLoss | Mean reduction |
| **Seed** | 42 (RANDOM_SEED) | Random seed for reproducibility |
| **LR Schedule** | Epochs 0-4: 1e-4, 5-9: 1e-5, 10-14: 1e-6 | Learning rate schedule |

#### Data Augmentation

| Augmentation | Parameters | Description |
|--------------|------------|-------------|
| **RandomResizedCrop** | 224, scale=(0.08,1.0), ratio=(0.75,1.33) | Random crop and resize for scale/position variation |
| **RandomHorizontalFlip** | p=0.5 | Random horizontal flip for left-right invariance |
| **ColorJitter** | brightness=0.2, contrast=0.2, factor∈[0.8,1.2] | Random brightness and contrast adjustment |
| **Normalize** | mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] | ImageNet normalization statistics |

#### Validation Preprocessing
- Resize(256) → CenterCrop(224) → [3,224,224] (deterministic)
- Normalize: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] - ImageNet normalization statistics applied to input images
- No augmentation (deterministic for fair evaluation)

#### Dataset Structure

| Component | Format | Description |
|-----------|--------|-------------|
| **Directory Structure** | `DATASET_ROOT/SUBFOLDER/person_id/image.jpg` | Organized by person ID subfolders |
| **ID Detection** | Numeric directory names | Scans subfolders for numeric directory names (person IDs) |
| **Image Formats** | .jpg, .jpeg, .png, .bmp, .tiff, .webp | Supported image file formats |
| **Mapping File** | `person_id_class_mapping.json` | Auto-generated: {person_id: class_index} |
| **Class Index** | 0-indexed | class_index starts at 0 for model training |

#### Train/Validation Split

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Ratio** | 80/20 (TRAIN_SPLIT=0.8) | 80% training, 20% validation |
| **Subsampling** | 1.0 (USE_PERCENT_OF_DATA) | Use 100% of available data |
| **Shuffle** | Random (seed=42, RANDOM_SEED) | Random shuffle before split for reproducibility |
| **Split Method** | random.shuffle(all_indices) before split | Shuffle all indices, then split |

#### Model Checkpointing

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Selection** | Highest validation accuracy | best_val_acc tracked across epochs |
| **Model File** | person_id_resnet50.pth | model.state_dict() only (weights, not full model) |
| **Mapping File** | person_id_class_mapping.json | Saved before training starts |
| **Save Condition** | if val_acc > best_val_acc | Only save when validation accuracy improves |

### 5.3 Inference Pipeline

#### Model Loading

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Architecture** | ResNet50 (custom fc layer) | Same as training architecture |
| **Weights** | person_id_resnet50.pth | torch.load with map_location=DEVICE |
| **Mapping** | person_id_class_mapping.json | Inverted: idx_to_class = {v: k for k, v in class_to_idx.items()} |
| **Device** | GPU/CPU auto | CUDA if available, falls back to CPU |
| **Mode** | model.eval() | No gradient computation, inference mode |

#### Image Preprocessing

| Step | Operation | Output Shape | Description |
|------|-----------|--------------|-------------|
| **Input** | RGB (PIL Image or file path) | [H,W,3] | Original image |
| **Resize** | Resize(256) | [256,W',3] | Resize to 256px height |
| **CenterCrop** | CenterCrop(224) | [224,224,3] | Center crop to 224×224 |
| **ToTensor** | ToTensor() | [3,224,224] | Convert to tensor, normalize to [0,1] |
| **Normalize** | Normalize(mean, std) | [3,224,224] | ImageNet stats: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] |
| **Batch** | unsqueeze(0) | [1,3,224,224] float32 | Add batch dimension |

**Note:** Different from Re-ID which uses Resize(256,128) without CenterCrop.

#### Person ID Prediction

| Step | Operation | Output | Description |
|------|-----------|--------|-------------|
| **Forward** | model(image) [torch.no_grad()] | Logits [1, num_classes] float32 | Model inference without gradients |
| **Prediction** | torch.argmax(outputs, dim=1) | int (class index) | Get class with highest probability |
| **ID Lookup** | idx_to_class[predicted_idx] | str (person_id) | Convert class index to person ID string |

### 5.4 Pipeline Orchestration

#### Complete Workflow

1. Tracking: autolabel.run_tracking(VIDEO_PATHS) → Total_Output2/camera_X/id_Y/frame_*.jpg + combined_captures.csv
2. Training: train.run_training(DATASET_ROOT, SUBFOLDERS) → person_id_resnet50.pth + person_id_class_mapping.json
3. Inference: inference.infer(image_path, model, idx_to_class) → person_id string

---

## 6. Quality Metrics

### 6.1 Speech-to-Text Quality
- Word Error Rate (WER): Compare transcriptions to ground truth (if available)
- Missing words: Percentage of words not transcribed
- Hallucination rate: Percentage of words added that weren't spoken
- Language detection accuracy: Correct language detected (for multilingual mode)

**Speaker Diarization Quality:**
- Average speaker confidence: Mean confidence score across all words (varies by K, theoretical baseline E[conf | K] = 1/K. For K=3: target near 0.333-0.364)
- Low confidence words: Percentage of words with confidence <0.6 (target <10%)
- Speaker label stability: Consistency across multiple runs (target >90%)
- Cluster quality: Silhouette score, within-cluster sum of squares

**User ID Detection Quality:**
- Speaker count accuracy: Correct K detected (when auto-detection implemented)
- Cluster stability: Variance in cluster centers across runs
- Speaker assignment accuracy: >85% correct assignments (requires ground truth)

### 6.4 Computer Vision - Person Detection Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Precision** | >0.85 | Detected persons that are actually persons |
| **Recall** | >0.80 | Actual persons that are detected |
| **FPR** | <0.15 | Non-person objects detected as persons |
| **Confidence** | >0.70 | Average YOLOv8 confidence score |

### 6.5 Computer Vision - Tracking Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Continuity** | >90% | Tracks maintained without ID switches |
| **ID Switch** | <0.1 | Switches per person per minute |
| **Fragmentation** | <1.2 | Track segments per person (ideally 1.0) |
| **Occlusion** | >70% | Occluded persons successfully tracked |

### 6.6 Computer Vision - Re-Identification Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Cross-camera** | >75% | Correct matches across cameras |
| **Similarity** | 0.5 | Cosine similarity threshold (SIMILARITY_THRESHOLD) |
| **Embedding** | High inter-person, low intra-person | ResNet50 2048-dim feature discriminative power |

### 6.7 Computer Vision - Person Classification Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Train** | >90% | Model performance on training set |
| **Val** | >85% | Model performance on validation set |
| **Test** | >80% | Model performance on unseen persons |
| **Balance** | ≥50 images per person ID | Training data distribution |

### 6.8 Multi-Modal Integration Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Sync** | ±0.5s | Audio and visual data alignment tolerance |
| **Matching** | Audio SPEAKER_XX ↔ Visual person_id | Participant matching |
| **Alignment** | Frame timestamps ↔ Audio word timestamps | Time alignment |

---

## 7. Common Issues & Solutions

### 7.1 Detection Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| **Low confidence** | Confidence <0.5 → missed detections | Lower threshold |
| **False positives** | Non-person objects detected as persons | Increase threshold |
| **Missed detections** | Persons not detected | Lower threshold, check video quality |

### 7.2 Tracking Issues
- **ID switches**: Increase IOU (0.3→0.4) or similarity (0.5→0.6)
- **Fragmentation**: Increase max_age (30→50)
- **Track loss**: Increase max_age

### 7.3 Re-Identification Issues
- **Cross-camera failures**: Lower similarity (0.5→0.4)
- **False matches**: Increase similarity (0.5→0.6)

### 7.4 Training Issues
- **Low accuracy** (<80%): More data (≥50/img), more epochs
- **Overfitting**: More augmentation, dropout
- **Poor generalization**: Diverse data, better augmentation

### 7.5 Multi-Modal Integration Issues
- **Time sync**: Alignment algorithm
- **Participant mismatch**: Manual mapping

---

## 8. Quality Rules

### 8.1 Detection Rules

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| **Confidence** | [0.3,0.7] | 0.5 | CONFIDENCE parameter |
| **Boxes** | Valid coordinates | - | x,y,w,h > 0, no NaN |
| **Aspect** | [0.3,3.0] | - | MIN_ASPECT, MAX_ASPECT parameters |

### 8.2 Tracking Rules

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| **IOU** | [0.2,0.5] | 0.3 | IOU_THRESHOLD parameter |
| **Similarity** | [0.4,0.7] | 0.5 | SIMILARITY_THRESHOLD parameter |
| **Max age** | [10,100] | 30 | MAX_AGE parameter (frames) |
| **IDs** | Sequential | - | id_0, id_1, ... per camera |

### 8.3 Training Rules

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| **Min images** | ≥50 | - | Per person ID |
| **Split** | 80/20 | 0.8 | TRAIN_SPLIT parameter |
| **Batch** | [16,64] | 32 | BATCH_SIZE parameter |
| **Epochs** | [10,50] | 15 | EPOCHS parameter |

### 8.4 Output Rules

| Component | Requirement | Description |
|-----------|-------------|-------------|
| **Model** | person_id_resnet50.pth | Required model file |
| **Mapping** | person_id_class_mapping.json | Required class mapping |
| **Output** | Total_Output2/camera_X/id_Y/camera_X_frame_*.jpg | Required directory structure |
| **CSV** | combined_captures.csv | Required metadata file [camera, image_name, track_id, frame, timestamp_sec] |

### 8.5 Multi-Modal Rules

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Timestamp** | ±0.5s tolerance | Audio↔video alignment |
| **Mapping** | Audio SPEAKER_XX ↔ Visual person_id | Required, manual mapping table |
| **FPS** | Video frame rate ↔ Audio sample rate | Must match |
| **Audio** | 16kHz sample rate | WAV format |
| **Video** | Consistent frame rate | Across all 6 cameras |

---

## 9. Performance Benchmarks

### 9.1 Detection Performance

| Component | CPU | GPU | Notes |
|-----------|-----|-----|-------|
| **YOLOv8** | ~0.1-0.3s/frame | ~0.01-0.05s/frame | Depends on resolution, 10-20× speedup on GPU |

### 9.2 Tracking Performance

| Component | CPU | GPU | Notes |
|-----------|-----|-----|-------|
| **Kalman** | ~0.01s/frame | ~0.01s/frame | Minimal overhead |
| **ResNet50 Re-ID** | ~0.05-0.2s/crop | ~0.01-0.05s/crop | Per person crop |
| **ResNet50 Classification** | ~0.05-0.2s/img | ~0.01-0.05s/img | Per image |

### 9.3 Training Performance

| Component | CPU | GPU | Notes |
|-----------|-----|-----|-------|
| **Training** | ~5-10h | ~1-3h | 1000 images, 15 epochs, batch_size=32, 5× slower on CPU |

### 9.4 Inference Performance

| Component | CPU | GPU | Notes |
|-----------|-----|-----|-------|
| **Inference** | ~0.05-0.2s/img | ~0.01-0.05s/img | Per image prediction |

### 9.5 Multi-Camera Performance

| Mode | Overhead | Notes |
|------|----------|-------|
| **Sequential** | 6× | 6 cameras, sequential processing |
| **Parallel** | ~1.2× | If implemented |

---

## 10. Stage-Specific Quality Metrics

### 10.1 Speech-to-Text (Transcription) Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Word Error Rate (WER)** | <10% | For clear audio |
| **Language detection accuracy** | >90% (monolingual), >80% (multilingual) | Correct language detected |
| **Timestamp precision** | ±0.01s | Accuracy for word boundaries |

### 10.2 Speaker Diarization Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Error rate** | ~20% (3 speakers) | Speaker assignment errors. Higher speaker counts increase errors due to K-means clustering limitations. Hallucinations may occur due to audio quality. |
| **Average speaker confidence** | Varies by K (E[conf | K] = 1/K) | Theoretical baseline: K=2: 0.5, K=3: 0.333, K=4: 0.25. Real-world (K=3): mean ~0.364, range [0.304, 1.000] |
| **Low confidence words** | <10% | Words with confidence <0.6 |
| **Speaker label stability** | >90% | Agreement across runs |

**Error Rate Notes**:
- Current performance: rough estimate ~20% error rate with 3 speakers (clear audio, fixed K); no formal evaluation (DER) was run
- Higher speaker counts increase error rate: K-means clustering becomes less reliable with more clusters (4+ speakers may have 25-30% error rate)
- Audio quality impact: Hallucinations and misclassifications can occur due to poor audio quality (background noise, low volume, overlapping speech)

### 10.3 User ID Detection Quality

| Metric | Target | Description |
|--------|--------|-------------|
| **Speaker count accuracy** | Correct K | When auto-detection implemented |
| **Cluster stability** | Low variance | In cluster centers across runs |
| **Speaker assignment accuracy** | >85% | Correct assignments (requires ground truth) |

### 10.4 Computer Vision - Person Detection Quality
- Detection precision: Percentage of detected persons that are actually persons (>0.85 target)
- Detection recall: Percentage of actual persons that are detected (>0.80 target)
- False positive rate: Non-person objects detected as persons (<0.15 target)
- Average detection confidence: Mean YOLOv8 confidence score (>0.70 target)

### 10.5 Computer Vision - Tracking Quality
- Track continuity: Percentage of tracks maintained without ID switches (>90% target)
- ID switch rate: Number of track ID changes per person per minute (<0.1 target)
- Track fragmentation: Number of track segments per person (<1.2 target, ideally 1.0)
- Occlusion handling: Percentage of occluded persons successfully tracked (>70% target)

### 10.6 Computer Vision - Re-Identification Quality
- Cross-camera matching accuracy: Percentage of correct person matches across cameras (>75% target)
- Cosine similarity distribution: Similarity scores for correct vs incorrect matches
- Feature embedding quality: ResNet50 embedding discriminative power

### 10.7 Computer Vision - Person Classification Quality
- Training accuracy: Model performance on training set (>90% target)
- Validation accuracy: Model performance on validation set (>85% target)
- Generalization: Model performance on unseen persons (>80% target, requires test set)
- Class balance: Distribution of training images per person ID (≥50 images per ID recommended)

### 10.8 Multi-Modal Integration Quality
- Synchronization accuracy: Audio and visual data aligned within ±0.5s
- Participant matching: Audio SPEAKER_XX matches visual person_id
- Multi-modal consistency: Agreement between audio speaker labels and visual participant IDs

---

## Summary

**Audio Processing Pipeline Quality**:

**Transcription Quality**:
- Word Error Rate (WER): 5-15% for clear audio (typical for Faster-Whisper)
- Hallucination Rate: 1-3% (model-generated text not in audio)
- Missing Word Rate: 2-5% (spoken words not transcribed)
- Transcription Accuracy: ~85-95% estimated (not 100%, expected for ASR models)

**Speaker Diarization Quality**:
- Error Rate: ~20% with 3 speakers (increases to 25-30% for 4+ speakers)
- Speaker Count Accuracy: 100% when K is specified (fixed K method)
- Average Speaker Confidence: Varies by K (E[conf | K] = 1/K). For K=3: mean ~0.364, range [0.304, 1.000]
- Speaker Label Stability: >90% (consistent labels across runs)
- Low Confidence Words: Majority have confidence <0.5 for K>2 (expected behavior, not a failure)

**Quality Monitoring Recommendations**:
1. Track confidence score distributions per K value (should match theoretical baseline 1/K)
2. Monitor transcription accuracy through manual review samples
3. Validate speaker assignments with ground truth when available
4. Monitor error rates across different speaker counts (K=2, 3, 4, 5+)
5. Track processing time and memory usage for performance optimization

**Key Metrics**:
- **Target Accuracy**: >90% speaker identification (not measured; no formal DER evaluation was run, rough estimate ~80% with 3 speakers)
- **Target Error Rate**: <10% (not measured; rough estimate ~20% with 3 speakers)
- **Confidence Calibration**: Mean confidence should match theoretical baseline (1/K) for each K value
- **Processing Time**: 30-120 minutes CPU for 60-minute audio (target: <2 hours, achieved)

---

**Copyright (c) 2026 Jeremy van Gorp**  
**Licensed under the MIT License. See LICENSE for details.**
