# TasteLab pipeline

A [Dagster](https://dagster.io/) pipeline that processes the multi-camera recordings of TasteLab sessions. It sorts and validates new recordings, transcribes and analyses the speech, and tracks people with re-identification. It ran in Docker on a BUas server; [Running it](#running-it) lists what it needs.

## Files

| File | Purpose |
|---|---|
| `tastelab_dagster_v5_nemo.py` | Dagster definitions: assets, jobs, schedule and sensor. Also contains `VideoProcessor`, which sorts raw recordings into sessions |
| `pre_validation_2.py` | Quality checks per session and the validation report |
| `transcribe_and_summarize.py` | Transcribes and summarises one video (called by the `transcribe_videos` asset) |
| `transcribe_files.py` | Transcription with faster-whisper and speaker diarization with NVIDIA NeMo |
| `whisper_words.py` | Word-level timestamps with faster-whisper |
| `summarize_transcript.py` | Summaries with Hugging Face BART models, with Pegasus-XSum as fallback |
| `run_all3.py` | Runs the NLP steps for a transcript one after another (called by the `nlp_pipeline` asset) |
| `analyze_dialogue_sentiment.py` | Sentiment and emotion per transcript segment |
| `keyword_cloud.py` | Keyword and phrase extraction (TF-IDF, spaCy if installed) |
| `sentiment_timeline.py` | Sentiment over time, for the timeline in the dashboard |
| `compare_transcripts.py` | Compares two transcripts with similarity metrics |
| `dashboard_exporter.py` | Exports the analysis results for the dashboard (CSV, JSON, SQLite) |
| `autolabel.py` | YOLOv8 person detection, Kalman-filter tracking and person crops |
| `train.py` | Trains the ResNet50 person re-identification classifier |
| `inference2.py` | Classifies tracked people and adds up their visits per camera |

## Jobs

| Job | Steps |
|---|---|
| `preprocessing_job` | Download raw videos, group them into sessions, validate them and upload the sorted sessions |
| `transcription_job` | Preprocessing, then transcription, NLP analysis and uploading the results |
| `full_pipeline_job` | `transcription_job` plus CV auto-labeling, which creates a labeling job for the dashboard |
| `full_cv_job` | Preprocessing, then CV auto-labeling |
| `cv_autolabel_job` | Person crops and a labeling job |
| `cv_training_job` | Trains the re-identification classifier and runs inference |

`daily_pipeline_schedule` runs `full_pipeline_job` every day at 20:00 (Europe/Amsterdam). `labeling_complete_sensor` polls the dashboard API (`/api/annotation/jobs`) and starts `cv_training_job` for every finished labeling job. The sensor is off by default.

## Storage (MinIO buckets)

| Bucket | Contents |
|---|---|
| `tastelab-videos/` | Raw uploaded recordings |
| `tastelab-videos-sorted/` | Sessions after sorting and validation |
| `tastelab-videos-processed/` | Transcripts and analysis results |
| `raw-crops/`, `labeling-jobs/`, `labeled-data/` | Person crops and labels for re-identification |
| `all-crops/` | All person crops of a session, used for inference |

## Configuration

| Setting | Default | Meaning |
|---|---|---|
| `FLASK_URL` (environment variable) | `http://localhost:5000` | Dashboard URL that the labeling sensor polls |
| rclone remote `tastelab` | none | MinIO connection for all downloads and uploads; see [`config/rclone.conf.example`](../config/rclone.conf.example) |

## Running it

The pipeline expects the Docker setup of the BUas server:

- the code in `/opt/dagster/app` and the data in `/opt/dagster/data`
- [`config/dagster.yaml`](../config/dagster.yaml) and [`config/workspace.yaml`](../config/workspace.yaml) in `$DAGSTER_HOME`
- an rclone remote called `tastelab` that points to MinIO
- FFmpeg (ffprobe), and an NVIDIA GPU for transcription and computer vision

The Docker images are not part of this copy. With the setup above in place, `dagster dev -f tastelab_dagster_v5_nemo.py` starts the Dagster UI on http://localhost:3000.

Main Python packages: `dagster`, `torch`, `torchvision`, `torchaudio`, `ultralytics`, `filterpy`, `opencv-python`, `faster-whisper`, `nemo_toolkit`, `transformers`, `sentence-transformers`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `Pillow`, `tqdm`, `psutil`, `requests` and optionally `spacy`.

## Not included

- `post_insights.py` (insight generation, used by `run_all3.py` and `dashboard_exporter.py`) and the optional helper `model_loader.py`
- The Docker images and the BUas deployment
- Sample recordings and outputs, because they contain personal data

## Credits

- Video intake, `VideoProcessor` and `pre_validation_2.py`: Lucas Duckworth
- Speech scripts: the pipeline version of Jeremy van Gorp's [`whisper_school_02`](../whisper_school_02/whisper_school_02/)
- Computer vision scripts: the pipeline version of Joey van Angelen's [`computer_vision`](../computer_vision/pipeline/) code
- Orchestration and NLP analysis: TasteLab team
