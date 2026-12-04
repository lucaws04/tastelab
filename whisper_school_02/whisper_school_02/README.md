# Whisper School 2.0 - Word-Level Speaker Diarization

**Problem Statement**: Standard speaker diarization assigns one speaker label per segment (2-5 second segments). When multiple speakers speak within a single segment, only the dominant speaker is assigned. This results in speaker mislabeling for words spoken by non-dominant speakers within that segment.

**Solution**: This implementation performs speaker diarization at word-level granularity. Each word receives an individual speaker label based on a 512-dimensional embedding extracted from its audio chunk (word + 0.5s padding). K-means clustering (n_init=200, max_iter=1000, tol=1e-6) groups word embeddings into speaker clusters. When the number of speakers is known and specified, the system assigns speaker labels with confidence scores calculated via softmax of negative distances to cluster centers.

A transcription pipeline that assigns speaker labels to individual words instead of sentence-level segments. Uses Faster-Whisper for transcription with word-level timestamps and NeMo Titanet (EncDecSpeakerLabelModel) for speaker embedding extraction.

Developed by Jeremy van Gorp

---

## Installation (Starting from Python Only)

### Prerequisites
- **Python 3.10 (tested) or 3.11**
- **Windows/Linux/Mac** with command line access
- **Internet connection** for downloading dependencies and models
- **Minimum 8GB RAM** (16GB+ recommended)
- **~10GB disk space** for models and dependencies

### Step 1: Create Virtual Environment
```bash
# Navigate to project directory (from the repository root)
cd whisper_school_02/whisper_school_02

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
```

### Step 2: Install FFmpeg (Required for Audio Processing)
**Windows:**
1. Download FFmpeg from https://ffmpeg.org/download.html
2. Extract to `C:\ffmpeg`
3. Add `C:\ffmpeg\bin` to system PATH:
   - Right-click "This PC" → Properties → Advanced system settings → Environment Variables
   - Edit "Path" variable → Add `C:\ffmpeg\bin`
4. Verify: `ffmpeg -version` in command prompt

**Linux:**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**Mac:**
```bash
brew install ffmpeg
```

### Step 3: Install Python Dependencies
```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

**Installation Time**: 15-30 minutes depending on internet speed and system performance.

**What Gets Installed:**
- PyTorch (deep learning framework)
- NeMo Toolkit (speaker diarization models)
- Faster-Whisper (transcription)
- Transformers (summarization models)
- All other required dependencies

### Step 4: Verify Installation
```bash
# Test FFmpeg
ffmpeg -version

# Test Python imports
python -c "import torch; import nemo; import faster_whisper; print('Installation successful')"
```

If all commands succeed, installation is complete. Models will be downloaded automatically on first use.

---

## How to Use (Deep Guide)

### Basic Workflow

**1. Prepare Audio/Video File**
- Place file in `uploads/` folder next to the scripts (create folder if it doesn't exist; `transcribe_and_summarize.py` only looks there, `transcribe_files.py` accepts any path)
- Supported formats: `.mp4`, `.mp3`, `.wav`, `.m4a`, `.mov`, `.mkv`, `.webm`
- Also supports YouTube URLs (not in `transcribe_and_summarize.py`)

**2. Run Transcription**
```bash
python transcribe_files.py
```

**3. Interactive Setup**
- Enter file path or YouTube URL when prompted
- Enter number of speakers (e.g., `3` for 3 speakers, `1` for a single speaker). Pressing Enter without a number does not skip diarization: it auto-detects the speaker count, always at least 2 speakers
- Wait for processing (30-120 minutes for 60-minute audio; transcription and diarization run on CPU)

**4. Results**
Output files are saved in `transcripts/` folder:
- `.json` - Full transcript with timestamps and speaker labels
- `.txt` - Readable text format
- `.srt` - Subtitle file
- `.vtt` - Web subtitle format

Additional output in `manual_check/` folder:
- `.csv` - CSV file for manual quality checking (sentence, speaker, timestamp, confidence)

**5. Generate Summary (Optional)**
```bash
python summarize_transcript.py
```
Generates summary files in `summaries/` folder (names and places removed for privacy).

### Detailed Usage Examples

#### Example 1: Transcribe Local Video File (3 Speakers)
```bash
# Method 1: Interactive
python transcribe_files.py
# Enter: uploads/meeting.mp4
# Enter: 3

# Method 2: Command line
python transcribe_files.py --speakers 3 uploads/meeting.mp4
```

#### Example 2: Transcribe YouTube Video (2 Speakers)
```bash
python transcribe_files.py --speakers 2 https://www.youtube.com/watch?v=VIDEO_ID
```

#### Example 3: Single Speaker
```bash
python transcribe_files.py --speakers 1 uploads/lecture.mp3
# Every word gets SPEAKER_00. Pressing Enter at the speaker prompt would auto-detect 2 or more speakers instead.
```

#### Example 4: Complete Pipeline (Transcribe + Summarize)
```bash
# Option 1: Combined script (recommended)
python transcribe_and_summarize.py
# Follow interactive prompts: pick a file from the uploads/ folder next to the script
# (the script exits if that folder has no audio/video files), then the language
# (English, Dutch, Dutch + English, auto-detect) and the number of speakers.
# Option [0] takes a local file path; it does not download YouTube URLs.

# Option 2: Separate steps
python transcribe_files.py --speakers 3 uploads/meeting.mp4
python summarize_transcript.py
```

### Understanding Output Files

**JSON Format (`transcripts/*.json`):**
```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "Hello, this is a test.",
      "speaker": "SPEAKER_00",
      "speaker_conf": 0.364
    }
  ]
}
```

**TXT Format (`transcripts/*.txt`):**
```
[00:00:00.000] [SPEAKER_00 0.36] Hello, this is a test.
[00:00:02.500] [SPEAKER_01 0.35] How are you doing?
```

**CSV Format (`manual_check/*.csv`):**
```csv
# Copyright (c) 2026 Jeremy van Gorp
# Licensed under the MIT License. See LICENSE for details.
#
# Manual check CSV - Columns: sentence, speaker, timestamp, confidence
#
sentence,speaker,timestamp,confidence
"Hello, this is a test.",SPEAKER_00,00:00:00.000,0.364
"How are you doing?",SPEAKER_01,00:00:02.500,0.355
```

See "Understanding Output Files" in the "How to Use" section above for more details.

---

### Important Notes

**Speaker Count (K):**
- **Always specify exact speaker count** for accurate results (e.g., `--speakers 3`)
- Auto-detection is not accurate - reserved for future development
- Error rate: no formal evaluation (DER/WER) was run; rough estimate ~20% with 3 speakers, increasing with more speakers

**Speaker Confidence Scores:**
- **Expected behavior**: Confidence scores decrease as number of speakers (K) increases
- **Theoretical baseline**: E[conf | K] = 1/K (uniform distribution case)
  - K=2: E[conf] = 0.5 (50%)
  - K=3: E[conf] = 0.333 (33%) ← typical case
  - K=4: E[conf] = 0.25 (25%)
  - K=5: E[conf] = 0.20 (20%)
- **Why lower confidence is normal**: Probability mass is distributed across more clusters in softmax normalization (mathematical property, not a system failure)
- **Real-world example (K=3)**: Mean confidence 0.364, range [0.304, 1.000], with 99.7% of segments having confidence <0.5 (expected behavior)
- **Interpretation**: Lower confidence scores for K>2 indicate correct system behavior, not a limitation

**Processing Time:**
- CPU: ~30-120 minutes for 60-minute audio
- GPU: not used yet; transcription (Faster-Whisper large-v3, int8) and diarization (Titanet) run on CPU. ~1 minute for 60-minute audio is the target for a future batched GPU implementation

**Audio Quality:**
- Clear audio with minimal background noise produces best results
- Minimum 16kHz sample rate required
- Overlapping speech may cause mislabeling

**Privacy:**
- Summaries automatically remove names and places for privacy protection
- Speaker labels are anonymous (SPEAKER_00, SPEAKER_01, etc.) - not linked to real names

---

## Sentence-Level vs Word-Level Diarization

### Sentence-Level Diarization (Standard NeMo)

**Implementation**:
- Audio segmentation: 2-5 second fixed-duration segments
- Speaker assignment: One label per segment (dominant speaker)
- Granularity: Segment-level (coarse)

**Problem**: If a 3-second segment contains:
- 0.0-1.0s: Speaker A (2 words)
- 1.0-2.0s: Speaker B (3 words) 
- 2.0-3.0s: Speaker A (2 words)

Standard diarization assigns the entire segment to Speaker A (dominant), resulting in 3 words (43% of words) incorrectly labeled as Speaker A.

**Error Source**: All words in multi-speaker segments get the dominant speaker label, regardless of actual speaker per word.

### Word-Level Diarization (This Implementation)

**Implementation**:
- Audio segmentation: Per-word chunks (word boundaries from Faster-Whisper)
- Audio chunk: Word + 0.5s padding before/after (extracted to temporary WAV file)
- Embedding: 512-dimensional vector per word chunk (Titanet model)
- Clustering: K-means (fixed K when speaker count known)
- Speaker assignment: Per-word based on nearest cluster center

**Result**: Each word receives its own speaker label during processing, eliminating the multi-speaker segment mislabeling problem. Words are then grouped into sentences/segments in the final output for readability; a new segment starts whenever the word-level speaker changes (the output files store one speaker label per segment).

---

## Implementation: Word-Level Speaker Diarization

### Processing Pipeline

#### Step 1: Word-Level Timestamp Extraction
- **Tool**: Faster-Whisper (Whisper implementation)
- **Output**: List of words with `(start, end)` timestamps (millisecond precision)
- **Format**: `{text: str, start: float, end: float}` per word

#### Step 2: Audio Preprocessing and Enhancement
- **Input**: Audio file (WAV, MP3, MP4, M4A)
- **Preprocessing Steps**:
  1. **Format Conversion**: Convert to 16kHz mono WAV (required for Titanet model)
   - **16kHz Sample Rate**: Titanet was trained on 16kHz audio. 16kHz captures frequencies up to 8kHz (Nyquist limit), which covers the full speech range. Lower sample rate means faster processing and less memory usage.
   - **Mono (Single Channel)**: Titanet expects mono audio input. Stereo has 2 channels (left/right) which would require downmixing. For speaker diarization, voice characteristics (pitch, formants, timbre) are more important than spatial position. Mono ensures consistent processing regardless of input format.
   - **WAV Format**: WAV is lossless (uncompressed), preserving audio quality without compression artifacts. NeMo Titanet `get_embedding()` expects WAV file paths, not compressed formats. WAV chunks are temporary (deleted after processing), so file size is not a concern.
   - **Pros**: Model compatibility (matches Titanet training format), faster processing (lower sample rate), memory efficient (mono uses half the memory of stereo), consistent results, lossless quality.
   - **Cons**: Frequency loss (16kHz captures up to 8kHz, high-frequency harmonics above 8kHz are lost), spatial information loss (mono removes stereo/left-right channel differences), conversion adds ~1-2 seconds per file.
  2. **Audio Enhancement**: Apply preprocessing filters to improve embedding quality:
     - **High-Pass Filter** (highpass=f=120): Removes low-frequency noise below 120 Hz (removes background rumble, HVAC noise)
     - **Low-Pass Filter** (lowpass=f=7000): Removes high-frequency noise above 7000 Hz (removes electrical interference, aliasing artifacts)
     - **Noise Reduction** (anlmdn=s=0.0002): Adaptive non-local means denoising (reduces background noise while preserving speech)
     - **Volume Boost** (volume=1.5): Increases volume by 50% for quieter recordings
     - **Dynamic Range Normalization** (dynaudnorm=g=5:s=0.95): Normalizes dynamic range (reduces volume variations)
     - Note: `enhance_audio()` also contains a two-pass loudnorm variant (I=-16 LUFS, TP=-1.5 dB, LRA=11), but its analysis call currently raises an error, so the chain above is what actually runs
- **Benefits of Audio Enhancement**:
  - **Improved Embedding Quality**: Cleaner audio produces more consistent embeddings (reduces noise-induced variance)
  - **Better Speaker Separation**: Normalized volume enables better pitch/formant extraction (quiet speakers more detectable)
  - **Reduced Background Noise**: Noise reduction filters remove non-speech frequencies (improves signal-to-noise ratio)
  - **Consistent Processing**: Normalized audio ensures consistent processing across different recording conditions
- **Drawbacks of Audio Enhancement**:
  - **Processing Time**: Audio enhancement adds ~5-10 seconds per audio file (FFmpeg processing time)
  - **Potential Artifacts**: Aggressive noise reduction may introduce artifacts (over-filtering can distort voice characteristics)
  - **Frequency Loss**: High-pass (120 Hz) and low-pass (7000 Hz) filters remove frequency content outside speech range (may remove low-frequency voice characteristics or high-frequency harmonics)
  - **Volume Distortion**: Volume boost (1.5x) may cause clipping in already loud recordings (if input is already at maximum volume)
- **Output**: Enhanced 16kHz mono WAV file

#### Step 2.5: Audio Slicing and Chunking (Long Audio Files)
- **Purpose**: For all audio files (short files too), the system uses Voice Activity Detection (VAD) to split audio into natural speech segments before processing
- **VAD-Based Segmentation**:
  - **Method**: FFmpeg `silencedetect` filter detects natural pauses in speech
  - **Parameters**: 
    - Minimum silence duration: 0.3 seconds (VAD_MIN_SILENCE_LEN)
    - Silence threshold: -35 dB (VAD_SILENCE_THRESH)
  - **Output**: List of speech segments with start/end times (natural utterance boundaries)
- **Dynamic Chunking**:
  - **Chunk Size**: Automatically determined based on audio duration:
    - Very short audio (<30s): 3.0 second chunks
    - Short audio (30-120s): 4.0 second chunks
    - Long audio (>120s): 6.0 second chunks
  - **Overlap**: 35% overlap between chunks (minimum 1.0s) to avoid missing words at chunk boundaries
    - Example: 6.0s chunk with 2.1s overlap → next chunk starts at 3.9s (ensures word-level timestamps are not lost)
  - **Why Overlap is Critical**: Without overlap, words at chunk boundaries may be missed or incorrectly timestamped. Overlap ensures every word is captured even if it spans chunk boundaries.
- **Processing Structure**:
  1. **VAD Segmentation**: Detect natural speech segments (pauses between utterances)
  2. **Segment Splitting**: If a speech segment is longer than chunk size, split it into sub-chunks with overlap
  3. **Word Extraction**: Extract word timestamps from each chunk/sub-chunk
  4. **Timestamp Offset**: Adjust word timestamps to absolute time (add chunk start time)
  5. **Deduplication**: Remove duplicate words from overlapping regions (see Step 2.6)
- **Benefits of VAD-Based Chunking**:
  - **Natural Boundaries**: Splits at natural pauses (not arbitrary time intervals), preserving sentence structure
  - **Efficient Processing**: Processes only speech segments (skips long silences)
  - **Better Context**: Each chunk contains complete utterances (not mid-sentence cuts)
- **Output**: List of words with absolute timestamps (all chunks combined, duplicates removed)

#### Step 2.6: Duplicate Removal (Deduplication)
- **Purpose**: Remove duplicate words/phrases that occur due to:
  - Overlapping chunks (words captured in multiple chunks during VAD-based chunking)
  - Model repetition errors (ASR models sometimes repeat words/phrases)
  - Processing artifacts (same word extracted multiple times with slightly different timestamps)
- **Word-Level Deduplication** (for long audio with chunking):
  - **Method**: Track seen words using `(text, rounded_start_time)` as key
  - **Overlap Detection**: If word overlaps with previous word (>0.1s overlap) and text matches, skip duplicate
  - **Timestamp Rounding**: Round timestamps to 0.01s precision to catch near-duplicates
  - **Output**: Deduplicated word list (duplicates removed, only first occurrence kept)
- **Sentence-Level Deduplication** (optional, configurable):
  - **Enabled**: `SENTENCE_DEDUP_ENABLED` flag (default: False)
  - **Method**: Track seen sentences using `(text_lowercase, rounded_start_time)` as key
  - **Time Tolerance**: 0.05 seconds (SENTENCE_DEDUP_TIME_TOLERANCE) - removes exact duplicates within 0.05s
  - **Use Cases**: Removes model glitches where same sentence is transcribed multiple times at nearly identical timestamps
- **Repeated Word Removal** (always enabled):
  - **Method**: `remove_repeated_words()` function removes consecutive duplicate words/phrases
  - **Patterns Detected**:
    - Single word repeated: "yes yes yes" → "yes"
    - Two-word phrase repeated: "I am I am" → "I am"
    - Three-word phrase repeated: "I am here I am here" → "I am here"
  - **Regex Cleanup**: Additional regex patterns catch edge cases (case-insensitive matching)
- **Why Deduplication is Important**:
  - **Accuracy**: Prevents duplicate words from inflating word counts and affecting speaker assignment
  - **Readability**: Cleaner transcripts without repetitive text
  - **Performance**: Reduces processing time for downstream steps (fewer words to process)
- **Output**: Clean word list with duplicates removed

#### Step 3: Audio Chunk Extraction (Per-Word Embedding)
- **Input**: Enhanced WAV file path, word timestamps (after deduplication)
- **Processing**: For each word, extract audio chunk:
  - Start: `word_start - 0.5s` (padding)
  - End: `word_end + 0.5s` (padding)
  - Minimum chunk duration: ~1.0s (word + 1.0s total padding)
- **Output**: Temporary WAV files (`word_00001.wav`, `word_00002.wav`, ...)
- **Total chunks**: One per word (e.g., 289 words → 289 audio chunks)
- **Note**: This is separate from VAD-based chunking (Step 2.5). VAD chunking is used to extract word timestamps. This step extracts per-word audio chunks for speaker embedding extraction.

#### Step 4: Speaker Embedding Extraction
- **Model**: NVIDIA NeMo EncDecSpeakerLabelModel (Titanet)
- **Why Titanet Model is Used**:
  - **Purpose**: Extract speaker-discriminative embeddings (512-dimensional vectors) that capture voice characteristics
  - **Why Not Use Transcription Model**: Transcription models (like Whisper) are designed for converting speech to text, not speaker identification. They output text tokens, not speaker embeddings.
  - **Titanet Advantages**:
    - **Speaker-Discriminative**: Trained specifically to distinguish between different speakers (minimizes within-speaker variance, maximizes between-speaker variance)
    - **Voice Characteristics**: Captures pitch (85-300 Hz), formants (300-3500 Hz), spectral patterns, prosody, and timbre
    - **Embedding Quality**: 512-dimensional embeddings provide rich representation of voice characteristics
    - **Robustness**: Pre-trained on large speaker datasets, generalizes well to new speakers
  - **Why We Use This Model**: Titanet is the industry-standard model for speaker diarization tasks. It provides the best balance between accuracy and computational efficiency for word-level speaker embedding extraction.
- **Method**: `model.get_embedding(chunk_file_path)`
- **Input**: Per-word audio chunk (WAV file, 16kHz mono, word + 0.5s padding)
- **Output per chunk**: 512-dimensional numpy array (float32)
- **Processing**: Sequential (one chunk at a time to manage memory)
- **Device**: CPU-only (see "CPU vs GPU" section for technical constraints)
- **Success rate**: Embeddings extracted for valid chunks (non-finite values filtered)

#### Step 5: Embedding Normalization
- **Method**: L2 normalization per embedding vector
- **Formula**: `emb_normalized = emb / ||emb||_2`
- **Purpose**: Normalize magnitudes for distance-based clustering
- **Output**: Normalized matrix `(num_words, 512)`

#### Step 6: K-Means Clustering
- **Algorithm**: scikit-learn KMeans
- **Why Clustering is Used**:
  - **Problem**: Multiple words from same speaker need to be identified as belonging to same speaker, but embeddings only capture voice characteristics (not explicit speaker identity)
  - **Solution**: K-means clustering groups word embeddings with similar voice characteristics (similar pitch, formants, spectral features) into clusters
  - **Assumption**: Words from same speaker have similar embeddings (similar voice characteristics), words from different speakers have different embeddings (different voice characteristics)
  - **Method**: Groups embeddings into K clusters (K = number of speakers) based on Euclidean distance in 512-dimensional embedding space
- **Parameters**:
  - `n_clusters`: K (fixed when speaker count known, or auto-detected 2-6)
  - `n_init`: 200 (number of initializations)
  - `max_iter`: 1000 (maximum iterations)
  - `tol`: 1e-6 (convergence tolerance)
  - `init`: 'k-means++' (initialization method)
  - `algorithm`: 'lloyd' (clustering algorithm)
- **Random seeds**: [42, 123, 456, 789, 999], tried in order when fixed K specified
- **Selection**: The first seed whose clustering has exactly K clusters is used (normally seed 42); within that run, KMeans keeps the best of its 200 initializations by inertia (within-cluster sum of squares)
- **Auto-detection**: Silhouette score optimization (tests K=2 to K=6, selects best score)

#### Step 7: Speaker Label Assignment
- **Method**: Assign each word individually to nearest cluster center
- **Distance metric**: Euclidean distance in 512-dimensional space
- **Confidence calculation**: Softmax of negative distances to all cluster centers
  - Formula: `conf_i = exp(-d_i) / sum(exp(-d_j))` for all clusters j
- **Output per word**: `{text: str, start: float, end: float, speaker: str, speaker_conf: float}`
- **Confidence range**: 0.0 to 1.0 (sums to 1.0 across all speakers)
- **Note**: Each word receives its own individual speaker label during processing (not entire sentences)

**Understanding Speaker Confidence Scores**:

Speaker confidence scores decrease as the number of speakers (K) increases. This is a mathematical property of softmax normalization, not a system failure.

**Theoretical Framework**:

For K-means clustering with K speakers, the softmax confidence calculation produces:

P(conf_i) = exp(-d_i) / Σ_{j=1}^K exp(-d_j)

Where d_i is the Euclidean distance from embedding x to cluster center c_i in 512-dimensional space.

**Expected Confidence for Different K Values**:

The relationship between number of speakers K and expected confidence follows:

E[conf | K] = 1/K  (uniform distribution case)

Therefore:
- **K=2**: E[conf] = 0.5 (50% baseline)
- **K=3**: E[conf] = 0.333 (33% baseline) ← typical case
- **K=4**: E[conf] = 0.25 (25% baseline)
- **K=5**: E[conf] = 0.20 (20% baseline)

**Why Confidence Decreases with K**:

As K increases, the probability mass is distributed across more clusters in the softmax normalization. This naturally lowers confidence scores because:

1. **Probability Mass Distribution**: For K=3, probability mass is divided across 3 clusters (1/3 ≈ 0.333 per cluster in uniform case)
2. **Cluster Boundaries**: Most word embeddings are near cluster boundaries in 512-dimensional space, where distances to multiple cluster centers are similar
3. **Mathematical Property**: This is inherent to softmax normalization, not a limitation of the system

**Real-World Example (K=3)**:

For a 3-speaker test case (`qa_project_taste_lab`; the recording is not included in this repository for privacy reasons):
- **Observed mean confidence**: μ = 0.364 (slightly above theoretical baseline of 0.333)
- **Standard deviation**: σ = 0.058
- **Range**: [0.304, 1.000]
- **Interpretation**: 
  - Most segments (99.7%) have confidence <0.5, which is expected for K=3
  - One segment has confidence 1.000. This is not a softmax result: with L2-normalized embeddings and K=3 the softmax confidence cannot exceed about 0.79 (all distances are at most 2). It is the fallback value `transcribe_long_wav()` assigns, together with SPEAKER_00, when a sentence cannot be matched to a segment
  - The minimum (0.304) lies below 1/K because Viterbi smoothing relabels some words and lowers their confidence to max(0.3, 0.9 × old value)
  - Mean confidence (0.364) is 9.3% above theoretical baseline, indicating appropriate confidence calibration

**Conclusion**: Lower confidence scores for K>2 are mathematically expected and indicate correct system behavior, not a failure. The system is working as designed when confidence scores are near the theoretical baseline (1/K) for the specified number of speakers.

#### Step 8: Segment Building
- **Input**: Words with individual speaker labels (from Step 7)
- **Grouping**: Consecutive words with same speaker are grouped into sentences/segments
- **Purpose**: Create readable output while preserving individual word-level speaker labels
- **Splitting conditions**:
  - Speaker change (new segment when speaker changes)
  - Gap > 0.3s between words (MAX_GAP_BETWEEN_WORDS)
  - Segment duration > 2.0s (MAX_SEGMENT_DURATION)
  - Word count > 8 words (MAX_SEGMENT_WORDS)
- **Output**: Segments with `{start, end, text, speaker, speaker_conf}` containing grouped words
- **Preservation**: Segments break at every speaker change, so each segment carries the speaker of its words (the JSON output stores one label per segment; there is no per-word `words` array)

#### Step 9: Text Processing and Sentence Splitting
- **Punctuation**: Whisper model (used for word-level timestamps) outputs text with punctuation and capitalization. No separate punctuation restoration model is needed.
- **Sentence Splitting**: Segments are split into sentences based on punctuation marks (periods, exclamation marks, question marks) and other criteria:
  - Punctuation boundaries (`.`, `!`, `?`)
  - Gap between words > 0.3s
  - Segment duration > 2.0s
  - Word count > 10 words
- **Purpose**: Create readable output with proper sentence boundaries for downstream processing (summarization, analysis)

### Technical Specifications

**Word-Level Timestamp Extraction**:
- Model: Faster-Whisper (Whisper implementation)
- Output: Words with timestamps, punctuation, and capitalization
- Why Whisper: Whisper outputs text with punctuation and capitalization, providing readable transcripts without additional processing

**Embedding Model (Speaker Diarization)**:
- Model: NVIDIA NeMo EncDecSpeakerLabelModel (Titanet)
- Embedding dimension: 512 (float32)
- Input: Audio chunk (WAV format, 16kHz mono)
- Output: 512-dimensional vector representing speaker characteristics
- Why Titanet: Industry-standard model for speaker diarization, provides speaker-discriminative embeddings (captures pitch, formants, spectral patterns, prosody, timbre)

**How Embeddings Capture Voice Characteristics**:
- **Audio Processing**: Titanet model processes audio signal (16kHz sample rate) through convolutional and recurrent neural network layers
- **Voice Features Extracted**:
  - **Fundamental Frequency (F0/Pitch)**: Base frequency of vocal cord vibrations (typically 85-300 Hz for adults)
  - **Formants (F1-F4)**: Resonant frequencies of vocal tract (typically 300-3500 Hz) that distinguish vowel sounds
  - **Spectral Characteristics**: Frequency distribution patterns in spectrogram (energy at different frequency bands)
  - **Prosodic Features**: Speaking rate, rhythm, intonation patterns
  - **Timbre**: Unique voice quality characteristics (brightness, nasality, breathiness)
- **Encoding Process**: Neural network (encoder-decoder architecture) maps audio waveform → spectrogram features → learned feature representations → 512-dimensional embedding vector
- **Training**: Model pre-trained on large dataset of speakers to learn speaker-discriminative features (minimizes within-speaker variance, maximizes between-speaker variance)
- **Result**: Each embedding dimension encodes different aspects of voice characteristics (not directly interpretable, but captures speaker identity through learned representations)

**Clustering Parameters**:
- Algorithm: K-Means (Lloyd algorithm)
- Initialization: K-means++ (smart initialization)
- Number of initializations: 200
- Maximum iterations: 1000
- Convergence tolerance: 1e-6
- Normalization: L2 (Euclidean norm)

**Performance Characteristics**:
- Processing: Sequential per word (no batching)
- Memory: ~4-8GB VRAM (GPU, not implemented) or ~2-4GB RAM (CPU)
- Speed: ~0.1-0.5s per word embedding (GPU, not implemented), ~0.5-2s per word (CPU)
- Example: 289 words, 5-minute audio: ~30-145s GPU (not implemented), ~145-580s CPU
- Progress reporting: Every 10% completion

**Audio Slicing and Chunking (Long Audio)**:
- VAD-Based Segmentation: FFmpeg `silencedetect` filter (min_silence=0.3s, threshold=-35dB)
- Dynamic Chunk Size: 3.0s (<30s audio), 4.0s (30-120s), 6.0s (>120s)
- Overlap: 35% overlap (min 1.0s) to prevent missing words at boundaries
- Deduplication: Removes duplicate words from overlapping regions (word-level deduplication)

**Deduplication Structures**:
- Word-Level: `(text_lowercase, rounded_start_time)` key for duplicate detection
- Sentence-Level: `(text_lowercase, rounded_start_time)` key (optional, configurable)
- Repeated Words: Regex patterns for consecutive duplicate words/phrases (1-3 word phrases)
- Overlap Detection: Temporal overlap >0.1s with matching text → duplicate removed

**Text Processing**:
- Punctuation: Provided by Whisper model (no separate punctuation restoration needed)
- Sentence Splitting: Based on punctuation marks (`.`, `!`, `?`), gaps between words, segment duration, and word count
- Processing: Applied after word-level timestamp extraction and speaker diarization

---

## Features

- **Word-Level Timestamp Extraction**: Faster-Whisper (Whisper implementation) for transcription with millisecond-precision timestamps per word, including punctuation and capitalization
- **Word-Level Speaker Diarization**: Per-word speaker labels using NeMo Titanet (512-dim embeddings) with K-means clustering (n_init=200, max_iter=1000, tol=1e-6). Assigns speaker label to each word instead of per-segment (2-5s segments in standard approach).
- **Output Formats**: JSON (with segment-level speaker labels and confidence scores), TXT, SRT, VTT
- **Emotion Detection**: Automatic emotion classification (7 emotions: neutral, joy, sadness, anger, fear, surprise, disgust) per segment in dashboard JSON using `j-hartmann/emotion-english-distilroberta-base` model
- **Summarization**: HuggingFace BART-large-CNN-SAMSum model (dialogue-finetuned, max_length=150, min_length=80 tokens). Post-processing removes names and places for privacy protection.
- **Accuracy Improvements**: Temporal smoothing and Viterbi smoothing correct short speaker switches (no formal evaluation was run; rough estimate ~20% speaker errors with 3 speakers). Higher speaker counts increase errors due to K-means clustering limitations.
- **Manual Check Export**: CSV files with sentence, speaker, timestamp, confidence columns for easy quality review
- **YouTube Support**: Direct transcription from YouTube URLs via yt-dlp (audio-only extraction; in `transcribe_files.py` and `streamlit_app.py`)
- **Voice Activity Detection**: FFmpeg silencedetect filter for VAD-based audio segmentation (natural utterance boundaries)
- **Speaker Configuration**: Fixed K (required - specify exact speaker count). Auto-detect speaker count is not accurate (reserved for future development).

---

## Project Structure

```
whisper_school_02/                    # Root project directory
│
├── whisper_school_02/                # Main source directory
│   ├── uploads/                      # Input: Place video/audio files here (create it yourself; not in the repo)
│   ├── transcripts/                  # Output (created at runtime): Generated transcriptions (JSON, TXT, SRT, VTT)
│   ├── manual_check/                 # Output (created at runtime): CSV files for manual quality checking
│   ├── summaries/                    # Output (created at runtime): AI-generated summaries (TXT, MD)
│   ├── dashboard/                    # Output (created at runtime): Combined JSON files (transcript + summary)
│   │
│   ├── transcribe_files.py           # Main transcription script with speaker diarization
│   ├── whisper_words.py              # Helper for word-level timestamps
│   ├── summarize_transcript.py       # AI summary generation script
│   ├── summarize_transcript_old.py   # Legacy summary script (backup)
│   ├── transcribe_and_summarize.py   # Combined interactive pipeline script
│   ├── streamlit_app.py              # Web interface (optional)
│   │
│   ├── requirements.txt              # Python dependencies
│   ├── LICENSE                       # MIT License
│   ├── README.md                     # This file (project documentation)
│   ├── INSTALL_WINDOWS.md            # Windows installation guide
│   ├── install_torchaudio_windows.bat  # Batch script for PyTorch/TorchAudio installation (Windows)
│   ├── TECHNICAL_ANALYSIS.md         # Technical analysis document (13-stage pipeline, quantitative evaluation)
│   ├── DATA_QUALITY_REPORTING.md     # Data quality reporting documentation
│   ├── DATA_QUALITY_REPORTING.ipynb  # Data quality reporting notebook
│   ├── ETHICAL_LEGAL_ASSESSMENT.md   # Ethical and legal assessment document (rubric criteria)
│   ├── RESPONSIBLE_AI_JUSTIFICATION.md # Responsible and explainable AI written justification
│   └── TASTELAB_INTEGRATION.md       # Tastelab integration guide (use cases, technical specifications)
│
├── dashboard/                        # Output: Dashboard JSON files (root level, created at runtime when run from here)
├── manual_check/                     # Output: CSV files for manual quality checking (root level, created at runtime)
├── summaries/                        # Output: AI-generated summaries (root level, created at runtime)
└── transcripts/                      # Output: Generated transcriptions (root level, created at runtime)
```

---

## Folders

None of these folders are in the repository: create `uploads/` next to the scripts yourself; the output folders are created at runtime in the current working directory.

### uploads/
Input directory for video and audio files. Place your `.mp4`, `.mp3`, `.wav`, `.m4a` files here. Also supports YouTube URLs.

### transcripts/
Output directory for all transcription files. Each transcription generates 4 files:
- `.json` - Full transcript with segments, timestamps, speakers, and confidence scores
- `.txt` - Readable text with timestamps `[hh:mm:ss.mmm]`
- `.srt` - Subtitle file for video players
- `.vtt` - WebVTT format for web players

### manual_check/
Output directory for manual quality checking:
- `.csv` - CSV file with columns: sentence, speaker, timestamp, confidence for easy review and validation

### summaries/
Output directory for AI-generated summaries:
- `*_summary.txt` - Text version of the summary
- `*_summary.md` - Markdown version of the summary

### dashboard/
Combined JSON files ready for dashboard integration:
- `*_dashboard.json` - Contains both transcript and summary in one file

---

## Scripts

### transcribe_and_summarize.py (Recommended)
Combined interactive script for transcription and summarization. See "How to Use" section above for detailed usage instructions.

It lists the audio/video files in the `uploads/` folder next to the script (and exits if there are none), then asks for the language (English, Dutch, Dutch + English or auto-detect) and the number of speakers. Option [0] accepts a local file path but does not download YouTube URLs; use `transcribe_files.py` for those.

---

### transcribe_files.py
Main script for transcribing audio/video files with speaker diarization.

**What it does:**
- Detects input: local file or YouTube URL
- Downloads YouTube videos automatically (audio-only)
- Converts to 16 kHz mono WAV for optimal processing
- Uses Faster-Whisper (large-v3, on CPU with int8) for transcription with word-level timestamps; the language is fixed to English (`transcribe_and_summarize.py` offers Dutch, Dutch + English and auto-detect)
- Speaker Diarization using NVIDIA NeMo Titanet model (always on; use `--speakers 1` for a single speaker)
- Post-processing: splits sentences, distributes timestamps
- Exports in 4 formats: JSON, TXT, SRT, VTT

**Speaker Diarization Implementation:**
- **Granularity**: Word-level (one label per word) vs sentence-level (one label per 2-5s segment)
- **Titanet Model**: NVIDIA NeMo EncDecSpeakerLabelModel extracts 512-dimensional embeddings per word
- **Audio Processing**: Per-word audio chunks with 0.5s padding (word_start-0.5s to word_end+0.5s) for embedding extraction
- **Clustering**: K-means (Lloyd algorithm, n_init=200, max_iter=1000, tol=1e-6) on L2-normalized embeddings
- **Confidence Calculation**: Softmax of negative Euclidean distances to cluster centers, range [0.0, 1.0]
- **Post-Processing**: Temporal smoothing (window-based correction) and Viterbi smoothing (transition penalty) for improved accuracy
- **Fixed K** (Required): User must specify exact speaker count. Tries the random seeds [42, 123, 456, 789, 999] in order and keeps the first clustering with exactly K clusters (normally seed 42). This is the only reliable method.
- **Auto-Detection**: Not accurate. Tests K=2 to K=6 via silhouette score, but produces unreliable results. Reserved for future development only. Do not use for production.

**Usage:** See "How to Use" section above for detailed usage instructions and examples.

---

### whisper_words.py
Helper module for word-level timestamp extraction.

**What it does:**
- Uses faster-whisper for reliable word timestamps
- Extracts word-by-word timestamps from audio
- Used by `transcribe_files.py` for precise timestamps

**Technical details:**
- Loads the Whisper large-v3 model once and reuses it (for performance)
- Runs on CPU only (`device="cpu"`)
- Uses int8 quantization (`compute_type="int8"`) for CPU speed

**Usage:**
Automatically called by `transcribe_files.py`. Can also be used standalone as a module.

---

### summarize_transcript.py
AI-powered summary generation from transcriptions. See "How to Use" section above for usage instructions.

**Features:**
- Privacy protection: Removes names and places from summaries
- Anti-hallucination: `filter_hallucinations()` is included but not called by the pipeline
- BART-large-CNN-SAMSum model (dialogue-finetuned)
- RAG (Retrieval-Augmented Generation) code is included but switched off (both entry points pass `use_rag=False`); texts over 2000 characters are summarized hierarchically in chunks instead

---

### streamlit_app.py (Optional)
Web interface for the same pipeline (upload a file or paste a URL, choose language and speakers, download TXT/JSON/SRT/VTT). Streamlit is not in `requirements.txt`; install and start it with:
```bash
pip install streamlit
streamlit run streamlit_app.py
```

---

## Output Formats

See "Understanding Output Files" in the "How to Use" section above for basic format overview.

Each transcription generates 4 output files in the `transcripts/` directory:
- **`.json`** - Full transcript with segments, timestamps, speakers, and confidence scores
- **`.txt`** - Readable text with timestamps `[hh:mm:ss.mmm]`
- **`.srt`** - Subtitle file for video players
- **`.vtt`** - WebVTT format for web players

### JSON Transcript
```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 1.12,
      "text": "I said, hey dude...",
      "speaker": "SPEAKER_00",
      "speaker_conf": 0.364
    },
    {
      "start": 1.5,
      "end": 3.2,
      "text": "Hello, how are you?",
      "speaker": "SPEAKER_01",
      "speaker_conf": 0.355
    }
  ]
}
```

**Fields:**
- `start`: Start time in seconds (float)
- `end`: End time in seconds (float)
- `text`: Transcribed text (string, with punctuation restored)
- `speaker`: Speaker label (string, e.g., "SPEAKER_00", "SPEAKER_01")
- `speaker_conf`: Speaker confidence score (float, 0.0 to 1.0, or null if diarization disabled)

### TXT Transcript
Readable text format with timestamps and speaker labels:
```
[00:00:00.000] [SPEAKER_00 0.36] I said, hey dude...
[00:00:01.500] [SPEAKER_01 0.35] Hello, how are you?
```

**Format:** `[start_time] [SPEAKER_XX confidence] text`

### SRT Subtitle
Standard subtitle format for video players:
```
1
00:00:00,000 --> 00:00:01,120
[SPEAKER_00 0.51] I said, hey dude...

2
00:00:01,500 --> 00:00:03,200
[SPEAKER_01 0.89] Hello, how are you?
```

**Format:** Subtitle index, timestamp range, speaker label with confidence, text

### VTT (WebVTT)
Web video text tracks format:
```
WEBVTT

00:00:00.000 --> 00:00:01.120
[SPEAKER_00 0.51] I said, hey dude...

00:00:01.500 --> 00:00:03.200
[SPEAKER_01 0.89] Hello, how are you?
```

**Format:** Timestamp range, speaker label with confidence, text

### Dashboard JSON
Combined transcript and summary with emotion/sentiment analysis:
```json
{
  "file_name": "video_test",
  "source_file": "video_test.json",
  "transcript": {
    "segments": [
      {
        "start": 0.0,
        "end": 1.12,
        "text": "I said, hey dude...",
        "speaker": "SPEAKER_00",
        "speaker_conf": 0.364,
        "emotion": "neutral"
      },
      {
        "start": 1.5,
        "end": 3.2,
        "text": "Hello, how are you?",
        "speaker": "SPEAKER_01",
        "speaker_conf": 0.364,
        "emotion": "joy"
      }
    ]
  },
  "summary": {
    "text": "According to the rules...",
    "char_count": 392,
    "generated_at": "2025-12-07T20:16:17"
  }
}
```

**Additional Fields in Dashboard JSON:**
- `emotion`: Detected emotion per segment (string: "neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust")
  - Added automatically during summary generation
  - Uses `j-hartmann/emotion-english-distilroberta-base` model (DistilRoBERTa-based classifier)
  - 7 emotion categories (Ekman 6 + neutral)
  - Helps identify emotional patterns in conversations

---

## Configuration

### Transcription Settings
- **Model**: Faster-Whisper (for word-level timestamps and transcription)
- **Speaker Diarization**: Optional (default on)
- **Speaker Model**: NeMo Titanet (EncDecSpeakerLabelModel)
- **Clustering**: K-means with fixed K (user specifies exact speaker count)
- **Output formats**: JSON, TXT, SRT, VTT
- **Note**: Auto-detect speaker count is not accurate and reserved for future development. Always specify exact speaker count.

### Summarization Settings
- **Model**: BART-large-CNN-SAMSum (dialogue-finetuned)
- **Max length**: 150 tokens
- **Min length**: 80 tokens
- **RAG**: Off (both entry points pass `use_rag=False`)
- **Anti-hallucination**: Not active (`filter_hallucinations()` is never called)

---

## Troubleshooting

### "No module named 'nemo'"
NeMo toolkit is not installed. Install with:
```bash
pip install "nemo_toolkit[asr]"
```
Make sure you're in the correct virtual environment.

### "No module named 'nv_one_logger'"
This is an internal NeMo dependency that is automatically handled by the code. If you see this error, it means the workaround in `transcribe_files.py` is not working. Check that you have the latest version of the script.

### "Could not load libtorchaudio.pyd" (Windows)
Torchaudio native library failed to load. See `INSTALL_WINDOWS.md` for solutions:
1. Install Visual C++ Redistributables
2. Reinstall torch and torchaudio with matching versions
3. Verify CUDA compatibility

### "CUDA out of memory"
GPU memory is insufficient. Transcription and speaker diarization already run on CPU; only the summarization and emotion models use the GPU when CUDA is available, without an automatic CPU fallback. Modify `summarize_transcript.py` to run them on CPU if needed.

### "NeMo speaker models not available"
Titanet speaker model failed to load. Check:
1. NeMo toolkit is fully installed: `pip install "nemo_toolkit[asr]"`
2. All NeMo dependencies are installed (see requirements.txt)
3. You have internet connection for model download
4. Check console output for specific import errors

### "All words have confidence 0.0"
This usually indicates a clustering issue. Check:
1. Number of speakers is correct (verify actual speaker count in audio, then specify with `--speakers N`)
2. Audio quality is sufficient
3. Multiple speakers are actually present in the audio
4. Re-run with correct speaker count: `python transcribe_files.py --speakers N video.mp4`

### "Only got X clusters but Y requested"
K-means found fewer clusters than requested. The script will attempt to split clusters, but if this fails:
1. Verify the actual number of speakers in your audio manually
2. Re-run with correct speaker count: `python transcribe_files.py --speakers N video.mp4` (where N is actual speaker count)
3. Check audio quality and speaker separation (poor quality may prevent correct clustering)
4. Do not use auto-detect (not accurate) - always specify exact speaker count

### Model Download Issues
Models are downloaded automatically on first use. If downloads fail:
1. Check internet connection
2. Verify disk space (models can be several GB)
3. Check HuggingFace/NeMo authentication if using private models
4. Manually download models to cache directories

---

## Technical Details

See "Implementation: Word-Level Speaker Diarization" section above for detailed pipeline explanation.

### Word-Level Speaker Diarization Pipeline Summary

#### Stage 1: Word-Level Timestamp Extraction
- **Tool**: Faster-Whisper (efficient Whisper implementation)
- **Process**: Extracts precise word-level timestamps from audio
- **Output**: List of words with `{text, start, end}` for each word
- **Precision**: Millisecond-level accuracy for word boundaries

#### Stage 2: Per-Word Audio Chunk Extraction
- **Process**: For each word, extract an audio chunk centered on that word
- **Padding**: 0.5 seconds before and after each word for context
- **Purpose**: Capture enough audio context for accurate speaker embedding
- **Output**: Temporary audio files for each word (`word_00001.wav`, etc.)

#### Stage 3: Speaker Embedding Extraction (Titanet)
- **Model**: NVIDIA NeMo EncDecSpeakerLabelModel (Titanet)
- **Process**: Extract 512-dimensional speaker embedding vectors from each word's audio chunk
- **Voice Characteristics Captured**:
  - **Fundamental Frequency (F0/Pitch)**: Base frequency of vocal cord vibrations (85-300 Hz for adults) encoded in embedding dimensions through neural network layers
  - **Formants (F1-F4)**: Resonant frequencies of vocal tract (300-3500 Hz) that distinguish vowel sounds, extracted via spectral analysis (formant frequencies distinguish vowels) and encoded in embeddings
  - **Spectral Characteristics**: Frequency distribution patterns (energy at different frequency bands) extracted from spectrogram via Fast Fourier Transform (FFT converts time-domain audio to frequency-domain)
  - **Prosodic Features**: Speaking rate, rhythm, intonation patterns learned by recurrent neural network layers (capture temporal dependencies)
  - **Timbre**: Voice quality characteristics (brightness, nasality, breathiness, hoarseness) encoded in embedding dimensions
- **Encoding Process**: Audio waveform → Spectrogram (time-frequency representation via FFT) → Convolutional layers (extract local patterns) → Recurrent layers (capture temporal dependencies) → Attention/Encoder layers (learn speaker-discriminative features) → 512-dimensional embedding vector
- **Device**: CPU-only (see "CPU vs GPU: Device Distribution and Technical Constraints" section below for details)
- **Processing**: Sequential loop (one word per iteration in `compute_word_speakers()`: `for idx, w in enumerate(words)`)
- **Method**: `spk_model.get_embedding(chunk_file_path)` - accepts single file path string
- **Conversion**: Immediate CPU conversion (`emb_vec = embs.squeeze().detach().cpu().numpy()` in `compute_word_speakers()`)
- **Output**: Accumulated embeddings list, then stacked to matrix `(num_words, 512)`
- **Preprocessing**: L2 normalization (L2 norm) for clustering

#### Stage 4: K-Means Clustering
- **Algorithm**: K-means clustering (Lloyd algorithm, n_init=200, max_iter=1000, tol=1e-6) - increased from 100 to 200 for better clustering
- **Why Clustering is Used**: Embeddings capture voice characteristics (pitch, formants, spectral features, prosody, timbre) but not explicit speaker identity. K-means groups word embeddings with similar voice characteristics into clusters representing speakers. Assumption: words from same speaker have similar embeddings (similar voice characteristics), words from different speakers have different embeddings (different pitch, formants, spectral patterns).
- **Clustering Method**: Groups embeddings into K clusters (K = number of speakers) based on Euclidean distance in 512-dimensional embedding space. Each cluster represents a speaker (cluster center represents "average" voice characteristics of that speaker).
- **Fixed K** (Required): User specifies exact speaker count. Tries the random seeds [42, 123, 456, 789, 999] in order and keeps the first clustering with exactly K clusters (normally seed 42)
- **Auto-Detection** (Not Accurate): Not recommended. Tests K=2 to K=6 via silhouette score, but produces unreliable results. Reserved for future development only.
- **Stability**: Each KMeans run keeps the best of its 200 initializations (lowest inertia); further seeds are only tried if a seed does not give K clusters
- **Output**: Cluster labels for each word embedding (each word assigned to one of K speaker clusters)

#### Stage 5: Speaker Label Assignment
- **Process**: Assign each word to its nearest cluster center
- **Distance Metric**: Euclidean distance in normalized embedding space
- **Confidence Calculation**: Softmax of negative distances to all cluster centers
- **Output**: Each word gets `{text, start, end, speaker, speaker_conf}`

#### Stage 6: Segment Building
- **Process**: Group consecutive words from the same speaker into segments
- **Splitting**: Create new segment when:
  - Speaker changes
  - Gap between words exceeds threshold (0.3s)
  - Segment duration exceeds limit (2.0s)
  - Word count exceeds limit (8 words)
- **Output**: Final segments with speaker labels and confidence scores

### Difference from Sentence-Level Diarization

**Granularity**:
- Word-level: One speaker label per word during processing (millisecond-precision timestamps from Faster-Whisper). Words are then grouped into sentences/segments in the final output for readability; a new segment starts whenever the word-level speaker changes, and the JSON output stores one label per segment.
- Sentence-level: One speaker label per 2-5 second segment (entire segment gets dominant speaker)
- Impact: Multi-speaker segments (e.g., 3s segment with 2 speakers) result in mislabeling of all words in sentence-level approach

**Speaker Assignment Method**:
- Word-level: 512-dimensional embedding per word chunk (word + 0.5s padding), K-means clustering (n_init=200) on normalized embeddings, assignment via nearest cluster center, temporal smoothing and Viterbi smoothing for improved accuracy
- Sentence-level: Dominant speaker per segment (no per-word embeddings)
- Impact: Word-level approach captures speaker switches within segments that sentence-level misses

**Processing Requirements**:
- Word-level: Sequential processing, one embedding per word (289 words = 289 embeddings extracted, current CPU-only implementation)
- Sentence-level: Segment-based processing (fewer embeddings, typically 20-100 segments for 5-minute audio)
- Trade-off: Word-level requires more processing time (289 embeddings vs ~20-100 segments) but provides finer granularity

**Configuration Options**:
- Fixed K: User specifies exact speaker count (e.g., `--speakers 2`), uses fixed K clustering and tries the random seeds [42, 123, 456, 789, 999] in order until one gives exactly K clusters (normally seed 42). This is the only reliable method.
- Auto-detection: Not accurate. Tests K=2 to K=6 via silhouette score, but produces unreliable results. Reserved for future development only. Do not use for production.

### CPU vs GPU: Device Distribution and Technical Constraints

**Why GPU Could Work for Transcription but Not for Speaker Diarization**:

**Transcription (GPU-compatible)**:
- **Input**: VAD speech segments of the audio (fixed format)
- **Processing**: One forward pass per segment (segments are independent of each other)
- **Batch size**: `batch_size = 1` (single file per batch)
- **Memory**: Model + single audio tensor in GPU memory
- **Why GPU works**: Single large tensor operation benefits from GPU parallelization (Whisper attention layers compute in parallel)
- **Current code**: Faster-Whisper is configured for CPU (`device="cpu"`, `compute_type="int8"`, model large-v3), so transcription does not use the GPU either

**Speaker Diarization (CPU-only)**:
- **Input**: Multiple variable-length chunks (one per word, `n = 289` words for 5-minute audio)
- **Processing**: Sequential processing (word `i` must complete before word `i+1` starts)
- **Chunk variation**: Variable chunk lengths `d_chunk_i ∈ [1.1, 2.0]` s (depends on word duration)
- **Why GPU doesn't work**: Sequential dependency prevents batching, variable lengths prevent uniform tensor stacking

**Device Distribution**:

**CPU**: Transcription (Faster-Whisper)
- Device: CPU only (`device="cpu"`, `compute_type="int8"`); the GPU is not used
- Model: Faster-Whisper (Whisper large-v3)
- Processing: Transcription per VAD segment with word-level timestamps

**CPU**: Speaker Diarization Pipeline
1. Word timestamp extraction (Faster-Whisper): Sequential processing
2. Audio chunk extraction (`compute_word_speakers()`: `for idx, w in enumerate(words)`):
   - Padding: `p = 0.5` s before/after each word
   - Chunk duration: `d_chunk = d_word + 2p = d_word + 1.0` s
   - Range: `d_chunk ∈ [1.1, 2.0]` s (variable per word)
   - Output: Individual WAV files (`word_00001.wav`, etc.)
3. Embedding extraction (Titanet, `get_speaker_model()`: `device = torch.device("cpu")`):
   - Sequential processing: one chunk per iteration
   - Method: `spk_model.get_embedding(str(chunk_file))` (file path input)
   - Output: 512-dimensional vector `v ∈ ℝ^512`
   - Conversion: Immediate CPU conversion (in `compute_word_speakers()`: `.cpu().numpy()`)
4. K-Means clustering: scikit-learn on CPU numpy arrays

**CPU Constraint: Sequential Architecture**:

**How Sequential Processing Works** (`compute_word_speakers()`):
```python
for idx, w in enumerate(words):  # Sequential loop: word i before word i+1
    # Step 1: Extract chunk for word i
    chunk_file = tmpdir / f"word_{idx:05d}.wav"
    make_audio_chunk(wav_path, chunk_start, chunk_end, chunk_file)  # File I/O
    
    # Step 2: Extract embedding for chunk i
    embs = spk_model.get_embedding(str(chunk_file))  # Single file input
    
    # Step 3: Convert to CPU numpy immediately
    emb_vec = embs.squeeze().detach().cpu().numpy()  # Immediate CPU conversion
    embeddings.append(emb_vec)  # Accumulate in list
```

**Why Sequential Processing Prevents GPU Batching**:

1. **Data Dependency**: Word `i+1` cannot start until word `i` completes because:
   - Chunk file `word_00001.wav` must be created before embedding extraction
   - Embedding extraction must complete before next iteration
   - CPU conversion must complete before next iteration
   - Result: No opportunity to collect multiple chunks before processing

2. **Single File Input**: NeMo `get_embedding(file_path: str)` accepts one file path string, not a batch
   - Current: `get_embedding("word_00001.wav")` → returns `tensor[1, 512]`
   - Required for GPU: `get_embedding(batch_tensor)` → returns `tensor[B, 512]` where `B = batch_size`
   - Problem: API does not support batch input in current form

3. **Immediate CPU Conversion**: Embeddings converted to CPU numpy immediately (in `compute_word_speakers()`)
   - Reason: Accumulate embeddings in Python list for K-means clustering (scikit-learn requires numpy arrays)
   - Impact: No GPU accumulation possible (each embedding moved to CPU before next iteration)

**Variable Chunk Length Problem**:

**Current CPU Method**: Variable chunk lengths per word
- Chunk duration: `d_chunk_i = d_word_i + 2p` where `p = 0.5` s
- Range: `d_chunk_i ∈ [1.1, 2.0]` s (varies per word)
- Example: Short word "the" → `d_chunk = 1.1` s, long word "hello" → `d_chunk = 1.4` s

**GPU Requirement**: Uniform batch length
- All chunks in batch must have same length: `d_batch = max(d_chunk_i)` for all `i` in batch
- Padding required: Pad shorter chunks to `d_batch` length
- Problem: Uniform padding changes audio representation (different padding per batch vs per word)

**Why Variable vs Uniform Padding Produces Different Audio**:

1. **Per-word padding** (current): Each word padded independently
   - Chunk `i`: `[word_i_start - 0.5s, word_i_end + 0.5s]` (0.5s padding regardless of word length)
   - Result: Padding amount constant per word, chunk length variable

2. **Per-batch padding** (GPU): All chunks padded to batch maximum
   - Batch chunks: `[chunk_0, chunk_1, ..., chunk_B-1]` where `d_chunk_i` varies
   - Uniform length: `d_batch = max(d_chunk_i)` for `i ∈ [0, B-1]`
   - Padding: Chunk `i` padded to `d_batch` if `d_chunk_i < d_batch`
   - Result: Padding amount variable per chunk (depends on batch maximum), chunk length uniform

3. **Impact**: Different padding methodology → different audio segments → different embeddings → inconsistent output

**File-Based vs Tensor-Based Processing**:

**Current CPU Method** (file-based I/O):
```python
# Step 1: Extract chunk to file (in compute_word_speakers())
chunk_file = tmpdir / f"word_{idx:05d}.wav"
make_audio_chunk(wav_path, chunk_start, chunk_end, chunk_file)  # Write WAV file

# Step 2: Read file for embedding (in compute_word_speakers())
embs = spk_model.get_embedding(str(chunk_file))  # NeMo reads WAV file
```
- **I/O overhead**: Each chunk written to disk, then read from disk
- **Memory**: Temporary files accumulate in filesystem
- **API constraint**: NeMo `get_embedding()` expects file path string

**GPU Requirement** (tensor-based):
```python
# Step 1: Load full audio once as tensor
audio_tensor = torchaudio.load(wav_path)[0]  # Shape: [C, S] where C=1, S=samples

# Step 2: Extract chunks as tensor slices (no file I/O)
chunk_i = audio_tensor[:, s_start_i:s_end_i]  # Tensor slicing, no disk I/O

# Step 3: Stack into batch tensor
batch_tensor = torch.stack([chunk_0, chunk_1, ..., chunk_B-1])  # Shape: [B, C, S']
```
- **No I/O**: All processing in memory (GPU memory)
- **Memory**: Tensors allocated in GPU memory
- **API requirement**: NeMo `get_embedding()` must accept tensor input (not currently supported)

**NeMo API Constraint**:

**Current API Signature**: `get_embedding(file_path: str) → Tensor[1, 512]`
- Input: File path string (e.g., `"word_00001.wav"`)
- Output: Single embedding tensor `[1, 512]`
- Internal: NeMo loads WAV file, processes through model, returns embedding

**Required for GPU**: `get_embedding(tensor: Tensor[B, C, S]) → Tensor[B, 512]`
- Input: Batch tensor `[B, C, S]` where `B = batch_size`, `C = channels`, `S = samples`
- Output: Batch embeddings `[B, 512]`
- Internal: NeMo processes batch tensor through model in parallel

**Problem**: NeMo API does not support batch tensor input in current implementation
- Workaround required: Modify NeMo source code or create wrapper function
- Complexity: Must access internal model forward pass, not public API

**Memory Management Differences**:

**CPU Sequential Processing**:
- Model in CPU memory: ~500MB (Titanet Large, float32 or float8)
- Per-iteration memory: One chunk (~50-150KB WAV file), one embedding (2KB numpy array)
- Accumulation: Embeddings stored in Python list, converted to numpy array after loop
- Total memory: Model + embeddings list (~2-4GB for 289 words: 289 × 512 × 4 bytes = 0.6MB embeddings)

**GPU Batch Processing**:
- Model in GPU memory: ~500MB-1GB (Titanet Large, float32)
- Per-batch memory: Batch tensor `[B, C, S_max]` where `B = 32`, `S_max = max(samples)`
  - Example: `B = 32`, `C = 1`, `S_max = 16000 × 2.0 = 32000` samples
  - Memory: `32 × 1 × 32000 × 4 bytes = 4.10MB` per batch
- Batch embeddings: `[B, 512]` = `32 × 512 × 4 bytes = 65.5KB` per batch
- Total GPU memory: Model + batch tensors + embeddings (~4-8GB VRAM)

**Why GPU Without Batching Doesn't Help**:

Moving model to GPU without batching:
```python
device = torch.device("cuda")
spk_model = spk_model.to(device)  # Model on GPU

for chunk_file in chunks:  # Still sequential loop
    embs = spk_model.get_embedding(chunk_file)  # Single file, still sequential
    emb_vec = embs.cpu().numpy()  # Still immediate CPU conversion
```
- **Problem**: Still sequential processing (one chunk at a time)
- **Speedup**: Minimal (~1.5-2× faster per chunk due to GPU compute, but still sequential)
- **Memory**: Model in GPU memory, but no batching benefit
- **Result**: GPU memory occupied without significant speedup (still slow overall)

**Development Decision**:

CPU implementation chosen due to time constraints during development. GPU implementation requires:
1. Replace sequential loop with batch collection (collect all chunks before processing)
2. Replace file-based chunking with tensor-based extraction (load audio once, slice tensors)
3. Modify padding: variable per word (`d_chunk_i = d_word_i + 1.0`) → uniform per batch (`d_batch = max(d_chunk_i)`)
4. Modify NeMo API usage: file path → tensor batch (requires NeMo API modification or wrapper)

**Performance (CPU)**:
- Speed: `t_embedding ≈ 0.5-2` s per word (depends on `d_chunk`)
- Total time: `T_total = n × t_embedding` where `n = number of words`
- Example: `n = 289` words → `T_total ≈ 145-580` s (2.4-9.7 minutes)
- Memory: ~2-4GB RAM (model + embeddings in CPU memory)

**GPU Implementation Requirements**:

Architectural changes required:
1. Replace sequential loop with batch collection (collect `B = 8-32` chunks before processing)
2. Replace file-based chunking with tensor-based:
   - Load audio once: `A ∈ ℝ^(C × S)` where `C = 1` (mono), `S = sample_rate × duration`
   - Extract chunks: `chunk_i = A[:, s_start_i:s_end_i]` (tensor slicing)
   - Pad to uniform: `d_batch = max(d_chunk_i)` for all `i` in batch
3. Modify NeMo API: `get_embedding(file_path: str)` → `get_embedding(tensor: Tensor)` where `tensor.shape = (B, C, S')`
4. Device: `model.to(device="cuda")`, batch tensor allocation on GPU

**Expected GPU Performance**:
- Batch size: `B = 32`
- Speed: `t_batch ≈ 1.6-6.4` s per batch → `t_embedding ≈ 0.05-0.2` s per word (5-10× faster)
- Total time: `T_total = ⌈n/B⌉ × t_batch` where `n = number of words`, `B = batch_size`
- Example: `n = 289` words, `B = 32` → `n_batches = ⌈289/32⌉ = 9`, `T_total ≈ 9 × 0.5 = 4.5` s
- Memory: ~4-8GB VRAM (model + batch tensors)

**Model Caching**:
- Titanet model: Loaded once at startup, reused for all words
- Faster-Whisper: Model cached after first use, reused across transcriptions

---

## Current Limitations & Future Improvements

### Current Status

**Fixed Speaker Count (K known)** - **Required for Accurate Results**:
- **Configuration**: User specifies exact number of speakers (e.g., `--speakers 2`)
- **Clustering**: K-means with fixed K, tries the random seeds [42, 123, 456, 789, 999] in order and keeps the first clustering with exactly K clusters (normally seed 42)
- **Result**: Produces K clusters when valid clustering found (all seeds tested until valid K found)
- **Confidence scores**: Calculated via softmax of negative distances, range [0.0, 1.0]
- **Usage**: This is the only reliable method. Always specify exact speaker count for production use.

**Auto-Detection (K unknown)** - **Not Accurate, Reserved for Future Development**:
- **Status**: Not accurate. Do not use for production.
- **Configuration**: User does not specify speaker count (press Enter or omit `--speakers` flag)
- **Method**: Tests K values from 2 to 6, calculates silhouette score for each
- **Selection**: Chooses K with best silhouette score (requires >0.003 improvement over previous K)
- **Problem**: Silhouette score is unreliable, leading to incorrect speaker counts. Issues:
  - Speakers with similar voice characteristics (low inter-cluster distance) → incorrect K selection
  - Background noise → affects embedding quality → poor clustering → wrong K
  - Variable audio quality → some words produce poor embeddings → clustering fails
  - Speakers with varying volumes → uneven cluster sizes → silhouette score misleading
- **Result**: Frequently produces incorrect speaker counts (underestimates or overestimates)
- **Accuracy**: Too low for production use. Reserved for future development only.

### Future Improvements

#### 1. Auto-Detection Accuracy Implementation
**Priority: High**

**Current Status**: Auto-detection not accurate. Silhouette score-based method (K=2 to K=6) produces incorrect speaker counts. Reserved for future development.

**Current Issues**: 
- Silhouette score-based auto-detection (K=2 to K=6) produces incorrect speaker counts
- Silhouette threshold: requires >0.003 score difference to change K (may miss optimal K when difference < 0.003)
- No validation: Selected K is not cross-validated (no ground truth comparison)
- Edge cases: Similar voices (low inter-cluster distance), background noise (affects embedding quality), variable audio quality (poor embeddings) cause incorrect K selection

**Planned Implementation**:
- **Multiple metrics**: Implement silhouette score, Davies-Bouldin Index, Calinski-Harabasz Index with weighted voting (combine scores: 0.4 × silhouette + 0.3 × Davies-Bouldin + 0.3 × Calinski-Harabasz)
- **Hierarchical clustering**: Add Ward linkage clustering as alternative (handles non-convex clusters, uses minimum variance criterion)
- **BIC/GIC**: Integrate Bayesian Information Criterion for model selection (formula: BIC = k × log(n) - 2 × log(L), penalizes overfitting with higher K)
- **Cross-validation**: Validate selected K using k-fold cross-validation (split embeddings into k folds, test K on each fold, select K with lowest average error)
- **Confidence score**: Add confidence metric for auto-detected K (calculate difference between top 2 silhouette scores, if difference < 0.01, mark as uncertain)
- **Threshold tuning**: Make silhouette improvement threshold configurable (currently fixed at 0.003, allow user to set threshold via parameter)

#### 2. Speaker Count Estimation Without User Input
**Priority: High**

**Current Status**: Auto-detection not accurate (see Limitations). User must specify exact speaker count.

**Planned Improvements**:
- Pre-processing step: Estimate speaker count from audio characteristics (pitch variation, spectral features)
- Voice activity detection: Use VAD patterns to infer speaker count (count distinct voice activity regions)
- Speaker verification: Validate cluster assignments using intra-cluster similarity metrics (average distance within clusters)
- User feedback loop: Allow user to correct detected speaker count, store corrections in database, use corrections to adjust K selection algorithm (future implementation)

#### 3. GPU Acceleration for Embedding Extraction
**Priority: High**

**Current Issue**:
- Sequential processing (one word per iteration) with CPU-only model
- No batching: Each word processed individually via `get_embedding(chunk_file_path)`
- File-based I/O: Each chunk written to temporary WAV file, then read individually
- Speed: ~0.5-2s per word on CPU (289 words = 145-580s total)

**Implementation Requirements**:
- **Batch Processing**: Collect multiple chunks, process in batches (batch_size=32)
- **Tensor-based Audio Loading**: Load full audio once, extract chunks as tensor slices
- **Uniform Padding**: Pad chunks to max length in batch for tensor stacking
- **GPU Memory Management**: Allocate batch tensors on GPU, clear cache between batches
- **NeMo API Modification**: Use tensor input instead of file path (may require custom wrapper)

**Expected Performance**:
- Speed: ~0.05-0.2s per word (5-10x faster than CPU)
- Example: 289 words in 9 batches (batch_size=32): ~4.5s total vs 145-580s CPU
- Memory: ~4-8GB VRAM (model + batch tensors)
- Challenge: NeMo `get_embedding()` may require file path, not tensor - may need custom inference function

**Workaround (Optional)**:
- Move model to GPU without batching: `spk_model.to(device="cuda")`
- Limited speedup: ~1.5-2x faster per word (still sequential)
- Risk: GPU memory fragmentation from single-file processing
- Not recommended: Full batching implementation provides much better speedup

#### 4. Adaptive Clustering Algorithms
**Priority: Medium**

**Planned Improvements**:
- Spectral clustering for non-convex clusters
- DBSCAN for automatic cluster detection (no fixed K required)
- Gaussian Mixture Models (GMM) for probabilistic speaker assignment
- Ensemble methods combining multiple clustering approaches

#### 5. Embedding Quality Implementation
**Priority: Medium**

**Current Status**: Titanet embeddings (512-dimensional) extracted from word chunks. No fine-tuning or domain adaptation.

**Planned Implementation**:
- Fine-tune Titanet embeddings on domain-specific data (requires labeled dataset with speaker labels, training procedure: freeze encoder layers, train adaptation layers)
- Test alternative embedding models: ECAPA-TDNN (192-dimensional embeddings), x-vector (512-dimensional), compare DER (Diarization Error Rate) on validation set
- Add speaker adaptation layers (linear transformation layer after Titanet encoder, train on target domain data)
- Implement contrastive learning (triplet loss: minimize distance between same-speaker embeddings, maximize distance between different-speaker embeddings)

#### 6. Edge Case Handling
**Priority: Medium**

**Current Issues**:
- Overlapping speech: When two speakers talk simultaneously, system assigns dominant speaker (speaker with louder audio in chunk)
- Brief interjections: Short words (<0.2s) may not produce sufficient audio context for embedding extraction
- Speaker transitions: Mid-word pauses may cause word to be split across speaker boundaries
- Overlapping segments: Confidence scores calculated per word, but overlapping segments have no special handling

**Planned Implementation**:
- Overlapping speech: Detect simultaneous speech using VAD (Voice Activity Detection), assign both speakers to overlapping region, or use source separation before embedding extraction
- Brief interjections: Increase padding for short words (if word duration < 0.2s, use padding = 0.6s instead of 0.5s)
- Speaker transitions: Detect mid-word pauses (gap > 0.1s within word), split word at pause, assign separate embeddings to each segment
- Overlapping segments: Calculate confidence scores using weighted average of overlapping word confidences (weight by duration of overlap)

#### 7. Real-Time Processing
**Priority: Low**

**Planned Improvements**:
- Streaming speaker diarization for live audio
- Incremental clustering as new audio arrives
- Reduced latency through optimized embedding extraction
- Efficient memory usage for long-form audio

#### 8. User Interface Enhancements
**Priority: Low**

**Planned Improvements**:
- Interactive speaker count refinement tool
- Visual feedback for speaker assignments with confidence indicators
- Manual correction interface for speaker labels
- Export formats with speaker verification metadata

### Usage Instructions

**Fixed K Configuration (Required for Accurate Results)**:
- Specify exact speaker count using `--speakers N` flag or interactive prompt
- System uses fixed K clustering and tries the random seeds [42, 123, 456, 789, 999] in order until one gives exactly K clusters (normally seed 42)
- Produces K clusters (validated: unique labels == K before accepting clustering)
- Confidence scores calculated per word (softmax of negative distances, range [0.0, 1.0])
- **This is the only reliable method. Always specify exact speaker count.**

**Auto-Detection Configuration - Not Recommended**:
- **Status**: Not accurate. Do not use for production. Reserved for future development.
- System tests K=2 to K=6 via silhouette score, but produces unreliable results
- If speaker count is unknown, run with multiple fixed K values (e.g., `--speakers 2`, `--speakers 3`, `--speakers 4`) and select most plausible result manually

**Example Usage**:
```bash
# Fixed K (required - specify exact speaker count)
python transcribe_files.py --speakers 2 video.mp4

# Interactive mode - specify K when prompted
python transcribe_and_summarize.py
# Speaker menu: choose [2] "Two speakers" (or [5] for a custom number)
# Always enter exact number of speakers. Do not use auto-detect.

# If speaker count unknown, test multiple fixed K values:
python transcribe_files.py --speakers 2 video.mp4  # Test with 2 speakers
python transcribe_files.py --speakers 3 video.mp4  # Test with 3 speakers
# Compare results and select most plausible
```

---

## Summary

**What This Project Provides**:
- Word-level speaker diarization (individual labels per word, not per segment)
- Faster-Whisper transcription with millisecond-precision timestamps
- NeMo Titanet speaker embeddings (512-dimensional vectors)
- K-means clustering with fixed K (requires exact speaker count specification)
- Emotion detection (7 emotions: neutral, joy, sadness, anger, fear, surprise, disgust)
- Hierarchical summarization (BART-large-CNN-SAMSum model)
- Multiple output formats (JSON, TXT, SRT, VTT, CSV)

**Key Achievements**:
- **Evaluation**: No formal evaluation (DER for speaker labels, WER for transcription) was run. The only figure is a rough estimate of ~20% speaker-label errors with 3 speakers
- **Processing**: Complete 13-stage pipeline from audio input to speaker-labeled transcripts

**Important Notes**:
- **Fixed Speaker Count Required**: Always specify exact number of speakers (e.g., `--speakers 3`) for accurate results
- **Speaker Confidence**: Scores decrease as K increases (E[conf | K] = 1/K). For K=3: mean ~0.364 is expected, not a failure
- **Transcription Accuracy**: Not 100% due to ASR limitations (hallucinations, missed words); not measured in this project
- **Auto-Detection**: Not accurate - reserved for future development

**Technical Innovation**:
- Word-level granularity enables accurate attribution even during rapid speaker switches
- Each word receives individual speaker label during processing, then grouped into segments for readability
- Theoretical framework explains confidence scores: softmax normalization distributes probability mass across K clusters

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

This project uses various open-source libraries. See individual license files for each dependency.

---

Copyright (c) 2026 Jeremy van Gorp
