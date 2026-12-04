# TasteLab: automated data pipeline for sensory research

TasteLab was an 18-week team capstone project at Breda University of Applied Sciences (BUas), from September 2025 to January 2026.

During a TasteLab taste test, ceiling-mounted cameras film the participants while they taste and talk. Before this project, someone had to sort, check and line up those recordings by hand before any analysis could start. Our team of six built a system that does this automatically. A Dagster pipeline organises and validates the recordings, transcribes and analyses the conversation, and tracks participants across cameras. The results end up in a dashboard for researchers.

> This is my (Lucas Duckworth's) portfolio copy of the project. It contains the code of the whole team, with credits per part in [Team & credits](#team--credits). My own work comes first.

## My contribution

I worked as a data engineer on the start of the pipeline: getting raw recordings into the system in a clean, checked state. I also wrote the project's GDPR and ethics documentation.

| Part | Code | What it does |
|---|---|---|
| Video organizer CLI | [`deployment/cli/`](deployment/cli/) | A command-line tool (click) that sorts a folder of raw camera recordings into sessions. It has a dry-run mode, a status overview and an export for the dashboard. By default it also downloads new recordings from MinIO and uploads the sorted sessions with rclone. A batch of empty test files lets you try it without real recordings. This was the first version of the organizer in the next row. |
| Video organizer in the pipeline | [`VideoProcessor`](pipeline/tastelab_dagster_v5_nemo.py#L181-L369) | Reads the file names of the camera recordings (`<experiment>-<camera>-video<N>-<YYYYMMDDHHMM>.mp4`) and puts recordings with the same start time in one session. It skips the camera streams on a fixed exclusion list and moves the rest to `YYYY-MM-DD/<experiment>_<HHMM>/` as `<camera>_video<N>.mp4`. Every session gets a `metadata.json` with the video durations (ffprobe). A `processed.json` records which files are done, so a re-run never processes a file twice. |
| Preprocessing stage | [`download_raw_videos` … `upload_sorted_videos`](pipeline/tastelab_dagster_v5_nemo.py#L456-L604), [`preprocessing_job`](pipeline/tastelab_dagster_v5_nemo.py#L1831-L1836) | Dagster assets that download new recordings from MinIO with rclone, sort and validate them, and upload the sorted sessions to a separate bucket. The transcription, computer vision and full pipeline jobs all start with this stage. |
| Data validation | [`pipeline/pre_validation_2.py`](pipeline/pre_validation_2.py) | Runs three checks per session: the number and size of the video files, codec and frame rate (ffprobe, on the first three videos), and the session metadata. Together they give a score from 0 to 100. A session is ready for processing when no check fails and the score is at least 60. The result goes into `pre_validation_report.json` in the session folder. In the pipeline, a failed session is logged as a warning and the run continues, so no recordings get lost. |
| GDPR and ethics | [`Ethics_and_legal_compliance.pdf`](docs/reports/Ethics_and_legal_compliance.pdf) | An 18-page legal and ethical compliance document. It covers the legal basis under the GDPR (AVG), data minimisation and storage limits, and privacy by design: camera positioning, re-identification without biometrics, anonymous speaker diarization and on-premise storage. It ends with a DPIA summary and a bias assessment of the detection and diarization models. |

## How the system works

<img src="docs/visuals/flowchart%20tastelab.png" alt="TasteLab flowchart: video input, validation and sorting, person detection and speech-to-text, model output, BUas AI server and MinIO, dashboard" width="520">

1. Intake and validation (my part). New recordings in MinIO are grouped into sessions, validated and uploaded to a sorted bucket.
2. Speech. Whisper transcribes the audio, and NVIDIA NeMo TitaNet embeddings with K-means give every word a speaker label. Hugging Face models then add an emotion per segment, a summary and keywords.
3. Computer vision. YOLOv8 detects people and a Kalman filter tracks them per camera. Researchers label the person crops in the dashboard. A ResNet50 classifier trained on those labels recognises participants across cameras, which shows how long each person stayed at each camera.
4. Dashboard. A Flask web app where researchers browse experiments, transcripts, emotions and tracking results, and label person crops.

Dagster runs these steps as jobs. A daily schedule starts the full pipeline, and a sensor starts the re-identification training when a labeling job is finished. Everything ran in Docker on a BUas server, with MinIO for storage and PostgreSQL behind the dashboard.

### The dashboard

Screenshots of the dashboard (built by Ayumi K.) with the synthetic demo data from [`seed_demo_data.py`](dashboard/seed_demo_data.py). No real participants are shown.

<img src="docs/visuals/screenshots/experiment-detail.png" alt="Experiment page: movement heatmap with participant positions, zone occupancy, emotion chart, transcript snippets, questions and action items" width="800">

<table>
  <tr>
    <td><img src="docs/visuals/screenshots/dashboard-home.png" alt="Home page with statistics, quick actions and the selected experiment" width="400"></td>
    <td><img src="docs/visuals/screenshots/detection-tracking.png" alt="Detection and tracking page with heatmap, zone occupancy and participants" width="400"></td>
  </tr>
</table>

## Team & credits

Team: Ayumi K., Jeremy van Gorp, Joey van Angelen, Lucas Duckworth, Scott Laans and Yash Yadav.

Code:

| Part | Folder | Made by |
|---|---|---|
| Video organizer CLI, video intake and data validation | [`deployment/cli/`](deployment/cli/), [`pipeline/`](pipeline/) (see [My contribution](#my-contribution)) | Lucas Duckworth |
| Dashboard (Flask) | [`dashboard/`](dashboard/) | Ayumi K. |
| Speech-to-text with word-level speaker diarization ("Whisper School 2.0") | [`whisper_school_02/`](whisper_school_02/whisper_school_02/) | Jeremy van Gorp |
| Person tracking and re-identification | [`computer_vision/`](computer_vision/) | Joey van Angelen |
| Pipeline orchestration, NLP scripts and deployment | [`pipeline/`](pipeline/), [`config/`](config/) | TasteLab team |

The speech and computer vision scripts in `pipeline/` are the versions of Jeremy's and Joey's work that were built into the Dagster pipeline.

Documents:

| Document | Author |
|---|---|
| [Ethics and legal compliance](docs/reports/Ethics_and_legal_compliance.pdf) | Lucas Duckworth |
| [Backend pipeline technical report](docs/reports/Backend%20-%20Technical%20Report.pdf) (Dagster, MinIO, Docker) | Yash Yadav |
| [Dashboard technical report](dashboard/docs/Technical_report_dashboard.pdf) | Ayumi K. |
| [Model evaluation and selection report](computer_vision/Iterations/Model_Evaluation_and_Selection_Report.pdf) | Joey van Angelen |
| [Flowchart](docs/visuals/Flowchart-TasteLab-Blauw.pdf) | Scott Laans |
| [Research proposal](docs/reports/Research_Proposal.pdf), [pitch](docs/reports/Pitch.pdf), [final report](docs/reports/final_report.pdf) | TasteLab team |

## Tech stack

| Area | Tools |
|---|---|
| Pipeline and data engineering | Python, Dagster, MinIO (S3-compatible object storage), rclone, FFmpeg/ffprobe, Docker |
| Speech and NLP | faster-whisper, NVIDIA NeMo (TitaNet), scikit-learn, Hugging Face Transformers, sentence-transformers, spaCy, Streamlit |
| Computer vision | PyTorch, Ultralytics YOLOv8, filterpy (Kalman filter), OpenCV, ResNet50 |
| Dashboard | Flask, Flask-Login, SQLAlchemy, PostgreSQL (SQLite for local runs), Jinja2, Bootstrap 5, Chart.js, ApexCharts |
| Code quality | pre-commit with black, isort, flake8 and autoflake |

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

### Dashboard with demo data

Tested with Python 3.11.

```bash
git clone https://github.com/lucaws04/tastelab.git
cd tastelab/dashboard
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python seed_demo_data.py      # optional: adds five synthetic demo experiments
python main.py
```

Open http://127.0.0.1:5000 and log in with `demo@example.com` and password `demo1234`. The demo experiments are made up. The real recordings and analyses are not part of this repository (see below), so without the seed script the dashboard starts empty. Manual annotation needs a MinIO server; [`dashboard/.env.example`](dashboard/.env.example) lists the settings.

### Video organizer CLI

See [`deployment/cli/README.md`](deployment/cli/README.md). With the included test files, `process --dry-run` and `process --no-download --no-upload` work without recordings or MinIO.

### Speech-to-text

Jeremy's tool runs on a normal CPU, so you can try it on your own audio file. It needs Python 3.10 or 3.11, FFmpeg and a few gigabytes of model downloads. See [`whisper_school_02/whisper_school_02/README.md`](whisper_school_02/whisper_school_02/README.md).

### Pipeline

The pipeline needs the BUas infrastructure: a MinIO server with the TasteLab buckets, an rclone remote, an NVIDIA GPU and the pipeline's Docker image. None of these are in this repository, so the pipeline can't run end to end here. The code is included to show how it works. See [`pipeline/README.md`](pipeline/README.md).

## Not in this repository

- Recordings, transcripts and other real data, because they contain personal data of participants (GDPR).
- Parts that depended on the private BUas infrastructure: the ETL module that synced pipeline results into the dashboard database, the pipeline's Docker images and a few helper scripts.
- The research papers we used. [`docs/references.md`](docs/references.md) has the links.

## Licenses

Each component has its own MIT license:

- [`deployment/cli/LICENSE`](deployment/cli/LICENSE) (Lucas Duckworth)
- [`dashboard/LICENSE`](dashboard/LICENSE) (Ayumi K.)
- [`computer_vision/pipeline/LICENSE`](computer_vision/pipeline/LICENSE) (Joey van Angelen)
- [`whisper_school_02/whisper_school_02/LICENSE`](whisper_school_02/whisper_school_02/LICENSE) (Jeremy van Gorp)

The reports in [`docs/`](docs/) belong to their authors.

## Contact

Lucas Duckworth · [lucasduckworth.nl](https://www.lucasduckworth.nl)
