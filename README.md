# TasteLab: automated data pipeline for sensory research

**18-week team capstone project · Breda University of Applied Sciences (BUas) · Sep 2025 – Jan 2026**

During a TasteLab taste test, ceiling-mounted cameras record the participants while they taste and talk. Before this project, someone had to sort, check and line up those recordings by hand before any analysis could start. Our team of six built a system that does this automatically. A Dagster pipeline organises and validates the recordings, transcribes and analyses the conversation, and tracks participants across cameras. The results end up in a dashboard for researchers.

> This is the portfolio copy of the project by **Lucas Duckworth**. It contains the code of the whole team, with credits per part (see [Team & credits](#team--credits)). My own work is listed first.

## My contribution

I worked as a **data engineer** on the start of the pipeline: getting raw recordings into the system in a clean, checked state. I also wrote the project's GDPR and ethics documentation.

| Part | Code | What it does |
|---|---|---|
| **Video organizer CLI** | [`deployment/cli/`](deployment/cli/) | Command-line tool (click) that sorts a folder of raw camera recordings into sessions, with a dry-run mode, a status overview, an export for the dashboard and optional MinIO download/upload via rclone. Includes a test batch, so you can try it without recordings. This was the first version of the video organizer below. |
| **Video organizer in the pipeline** | [`VideoProcessor`](pipeline/tastelab_dagster_v5_nemo.py#L181-L369) | Reads the file names of the camera recordings (`<experiment>-<camera>-video<N>-<YYYYMMDDHHMM>.mp4`) and groups the recordings of one session by their start time. It leaves out camera streams that are not used for analysis (configurable list) and moves the rest to `YYYY-MM-DD/<experiment>_<HHMM>/` as `<camera>_video<N>.mp4`. For every session it writes a `metadata.json` with the video durations (ffprobe). A `processed.json` keeps track of handled files, so a re-run never processes the same file twice. |
| **Preprocessing stage** | [`download_raw_videos` … `upload_sorted_videos`](pipeline/tastelab_dagster_v5_nemo.py#L456-L604), [`preprocessing_job`](pipeline/tastelab_dagster_v5_nemo.py#L1831-L1836) | Dagster assets that download new recordings from MinIO with rclone, sort and validate them, and upload the sorted sessions to a separate bucket. Every other job (transcription, computer vision, full pipeline) starts with this stage. |
| **Data validation** | [`pipeline/pre_validation_2.py`](pipeline/pre_validation_2.py) | Runs three quality checks per session: the number and size of the video files, codec and frame rate (ffprobe), and the session metadata. Together they give a score from 0 to 100. A session is marked as ready for processing when no check fails and the score is at least 60. The result is saved as a JSON report next to the videos. In the pipeline, a session that fails is flagged in the logs instead of stopping the run, so no recordings get lost. |
| **GDPR & ethics** | [`Ethics_and_legal_compliance.pdf`](docs/reports/Ethics_and_legal_compliance.pdf) | Legal and ethical compliance document (18 pages). It covers the legal basis under the GDPR (AVG), data minimisation and storage limits, and privacy by design: camera positioning, re-identification without biometrics, anonymous speaker diarization and on-premise storage. It also contains a DPIA summary and a bias assessment of the detection and diarization models. |

## How the system works

<img src="docs/visuals/flowchart%20tastelab.png" alt="TasteLab flowchart: video input, validation and sorting, person detection and speech-to-text, model output, BUas AI server and MinIO, dashboard" width="520">

1. **Intake and validation** (my part): new recordings in MinIO are grouped into sessions, validated and uploaded to a sorted bucket.
2. **Speech**: transcription with Whisper and word-level speaker diarization (NVIDIA NeMo TitaNet embeddings with K-means). This is followed by sentiment and emotion analysis, keyword extraction, a summary and a sentiment timeline (Hugging Face Transformers).
3. **Computer vision**: YOLOv8 person detection with Kalman-filter tracking per camera. Researchers label the person crops in the dashboard (human in the loop). A ResNet50 classifier trained on those labels then recognises participants across cameras and calculates how long they stay at each location.
4. **Dashboard**: a Flask web app where researchers browse experiments, transcripts, emotions and tracking results, and label person crops.

Dagster runs these steps as jobs, with a daily schedule and a sensor that starts the re-identification training once a labeling job is done. Everything ran in Docker on a BUas server, with MinIO for storage and PostgreSQL behind the dashboard.

## Team & credits

Team: Ayumi K., Jeremy van Gorp, Joey van Angelen, Lucas Duckworth, Scott Laans and Yash Yadav.

**Code**

| Part | Folder | Made by |
|---|---|---|
| Video organizer CLI, video intake and data validation | [`deployment/cli/`](deployment/cli/), [`pipeline/`](pipeline/) (see [My contribution](#my-contribution)) | Lucas Duckworth |
| Dashboard (Flask) | [`dashboard/`](dashboard/) | Ayumi K. |
| Speech-to-text with word-level speaker diarization ("Whisper School 2.0") | [`whisper_school_02/`](whisper_school_02/whisper_school_02/) | Jeremy van Gorp |
| Person tracking and re-identification | [`computer_vision/`](computer_vision/) | Joey van Angelen |
| Pipeline orchestration, NLP scripts and deployment | [`pipeline/`](pipeline/), [`config/`](config/) | TasteLab team |

The speech and computer vision scripts in `pipeline/` are the versions of Jeremy's and Joey's work that were integrated into the Dagster pipeline.

**Documents**

| Document | Author |
|---|---|
| [Ethics and legal compliance](docs/reports/Ethics_and_legal_compliance.pdf) | Lucas Duckworth |
| [Backend pipeline technical report](docs/reports/Backend%20-%20Technical%20Report.pdf) (Dagster, MinIO, Docker) | Yash Yadav |
| [Dashboard technical report](dashboard/docs/Technical_report_dashboard.pdf) | Ayumi K. |
| [Model evaluation and selection report](computer_vision/Iterations/Model_Evaluation_and_Selection_Report.pdf) | Joey van Angelen |
| [Flowchart](docs/visuals/Flowchart-TasteLab-Blauw.pdf) | Scott Laans |
| [Research proposal](docs/reports/Research_Proposal.pdf), [pitch](docs/reports/Pitch.pdf), [final report](docs/reports/final_report.pdf) | TasteLab team |

## Tech stack

- **Pipeline & data engineering:** Python, Dagster, MinIO (S3-compatible object storage), rclone, FFmpeg/ffprobe, Docker
- **Speech & NLP:** faster-whisper, NVIDIA NeMo (TitaNet), scikit-learn, Hugging Face Transformers, sentence-transformers, spaCy
- **Computer vision:** PyTorch, Ultralytics YOLOv8, filterpy (Kalman filter), OpenCV, ResNet50
- **Dashboard:** Flask, Flask-Login, SQLAlchemy, PostgreSQL (SQLite for local runs), Jinja2, Bootstrap 5, Chart.js, ApexCharts
- **Code quality:** pre-commit with black, isort, flake8 and autoflake

## Repository structure

```
tastelab/
├── pipeline/                # Dagster pipeline: intake, validation, speech, NLP and CV steps
├── deployment/cli/          # Video organizer CLI (standalone version of the intake step)
├── dashboard/               # Flask dashboard for researchers
├── whisper_school_02/       # Speech-to-text with word-level speaker diarization
├── computer_vision/         # Person tracking and re-identification (notebooks and pipeline)
├── config/                  # Dagster and rclone configuration (example values only)
├── docs/                    # Reports, research proposal, pitch, visuals and references
├── docker_compose.yml       # Dashboard deployment on the BUas server (Portainer)
├── .pre-commit-config.yaml  # Code style hooks
└── .flake8                  # flake8 settings
```

## Running the code

### Dashboard (runs locally)

Tested with Python 3.11.

```bash
git clone https://github.com/lucaws04/tastelab.git
cd tastelab/dashboard
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Open http://127.0.0.1:5000 and create an account via **Sign up**. Without any configuration the dashboard uses a local SQLite database and starts empty. The experiment data came from the BUas MinIO server, which is only reachable inside the university. To connect a PostgreSQL database or MinIO server, set the environment variables from [`dashboard/.env.example`](dashboard/.env.example).

### Video organizer CLI (runs locally)

See [`deployment/cli/README.md`](deployment/cli/README.md). It comes with a batch of empty test files, so `process --dry-run` and `process --no-download --no-upload` work without any recordings or MinIO.

### Pipeline

The pipeline needs the BUas infrastructure: a MinIO server with the TasteLab buckets, an rclone remote, an NVIDIA GPU and the pipeline's Docker image. Those are not part of this repository, so the pipeline cannot run end to end here. The code is included to show the implementation. See [`pipeline/README.md`](pipeline/README.md).

## Not in this repository

- **Recordings, transcripts and other sample data.** They contain personal data of participants (GDPR).
- **Parts that depended on the private BUas infrastructure:** the ETL module that synced the pipeline results into the dashboard database, the pipeline's Docker images, and a few helper scripts.
- **Research papers we used.** See [`docs/references.md`](docs/references.md) for the links.

## Licenses

Each team member's component has its own MIT license:

- [`dashboard/LICENSE`](dashboard/LICENSE) (Ayumi K.)
- [`computer_vision/pipeline/LICENSE`](computer_vision/pipeline/LICENSE) (Joey van Angelen)
- [`whisper_school_02/whisper_school_02/LICENSE`](whisper_school_02/whisper_school_02/LICENSE) (Jeremy van Gorp)

The reports in [`docs/`](docs/) belong to their authors.

## Contact

Lucas Duckworth · [lucasduckworth.nl](https://www.lucasduckworth.nl)
