# TasteLab Dashboard

A Flask-based research analytics platform that turns the output of the TasteLab pipeline into visualizations and analyses for researchers. It helps them make sense of multimodal experiment data with views for speech analysis and for tracking people across the camera feeds.

**Project Duration:** September 1, 2025 - January 23, 2026

## Overview

The TasteLab Dashboard bridges the gap between raw data collection and academic research by automating complex analysis workflows. It specifically addresses challenges such as limited student accessibility, inefficient manual data merging, and the labor-intensive nature of manual annotation.

## Key Features

- **Speech-to-Text & Analysis:** Transcripts of each experiment with AI-generated summaries, detected questions, keywords and emotions per segment
- **People Tracking:** See where each participant was during the experiment, based on the person re-identification results
- **Movement Heatmaps:** Visualize which camera zones were visited most and identify movement patterns
- **Interactive Timeline:** Step through an experiment with a timeline slider, together with the timestamped transcript segments
- **Emotion Detection:** Emotion and sentiment per transcript segment
- **Manual Annotation:** Label person crops (human in the loop) so the re-identification model can be trained
- **Research-Friendly UI:** Designed for non-technical researchers with a modern, intuitive interface

## Original Hosting

During the project the dashboard ran on a private BUas server. Because it handles sensitive research data, it was only reachable from the BUas campus network or through the BUas VPN. This portfolio copy runs locally (see [Getting Started](#getting-started)).

## Data Connectivity & ETL Pipeline

In the original setup an ETL (Extract, Transform, Load) module (`sync/`) fetched the pipeline results from the MinIO storage server and loaded them into PostgreSQL, automatically every 24 hours or manually with the **Sync Data** button.

The `sync/` module is **not part of this copy**, because it depended on the private BUas MinIO server. Without it the **Sync Data** button shows an error message, and the daily sync is turned off (`SCHEDULER_ENABLED=false`).

## Getting Started

### Prerequisites

- [**Python 3.9+**](https://python.org/downloads/) (tested with Python 3.11)
- [**Git**](https://git-scm.com/downloads/)
- [**PostgreSQL**](https://www.postgresql.org/download/) (optional: without it the dashboard uses a local SQLite file)

### Installation

1. **Clone the repository and go to the dashboard folder**
   ```bash
   git clone https://github.com/lucaws04/tastelab.git
   cd tastelab/dashboard
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
   ```

3. **Install the required packages**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python main.py
   ```

   The application now runs at `http://127.0.0.1:5000/`. Create an account via **Sign up**. On first start the database tables are created automatically.

### Configuration

All settings come from environment variables; [`.env.example`](.env.example) lists them. Without any of them the dashboard starts with a local SQLite database (`instance/tastelab.db`) and a development secret key.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///tastelab.db` | Database connection, for example `postgresql://username:password@localhost:5432/tastelab` |
| `SECRET_KEY` | development key | Flask session key; always set it in production |
| `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_SECURE` | not set | MinIO connection, only needed for manual annotation and re-ID labeling |
| `SCHEDULER_ENABLED` | `false` | Daily MinIO sync (needs the `sync/` module) |

## Project Structure

```
dashboard/
├── docs/                         # Documentation
│   ├── README.md                 # Documentation guide
│   ├── researcher_manual.md      # Manual for researchers
│   └── Technical_report_dashboard.pdf
│
├── static/                       # CSS and images
│   ├── css/                      # Stylesheets per page (base, home, experiments, ...) + README.md
│   └── images/                   # 404.jpg, 500.jpg, buas.gif + README.md
│
├── templates/                    # Jinja2 HTML templates (base, home, experiments, speech-to-text,
│                                 # detection-tracking, manual-annotation, ...) + README.MD
│
├── .env.example                  # Environment variables
├── auth.py                       # Authentication (login, sign-up, profile)
├── config.py                     # Configuration settings
├── db_names.py                   # Database table and column names
├── main.py                       # Main Flask application (local development)
├── main_docker.py                # Entry point inside the Docker container
├── minio_config.py               # MinIO client and buckets
├── models.py                     # Database models
├── reid_blueprint.py             # Person re-identification labeling routes
├── views.py                      # Page and API routes
├── requirements.txt              # Python dependencies
└── LICENSE
```

## Architecture & Code Organization

The application follows a modular Flask architecture:

* **`views.py`**: Handles the application routing and logic. It defines the Blueprints, manages URL endpoints (like `/experiments`, `/profile`), and connects the frontend templates to the backend data.
* **`models.py`**: Defines the database schema using SQLAlchemy. It represents the data structure (Users, Experiments, NLP Analysis) as Python classes.
* **`db_names.py`**: A centralized configuration file containing constant strings for table and column names. This ensures consistency across the application and makes refactoring database schema names safer and easier.
* **`minio_config.py`**: Creates the MinIO client from environment variables and defines the buckets for manual annotation.

> **Note:** Detailed documentation for specific modules can be found in the `README.md` files in their subdirectories.

## Dependencies

The project uses the following main packages:

- **Flask 3.1.2**
- **Flask-Login 0.6.3**
- **Flask-SQLAlchemy 3.1.1**
- **Flask-APScheduler 1.13.1**
- **MinIO client 7.2.20**

For a complete list, see [`requirements.txt`](requirements.txt).

## Development

`python main.py` runs the app with debug mode on. The auto-reloader is off (`use_reloader=False`), so restart the app after changing the code.

## Troubleshooting

**Issue: `python: command not found`**
- Make sure Python is installed and added to your system PATH
- Try using `python3` instead of `python`

**Issue: `pip: command not found`**
- Try using `python -m pip` instead of `pip`

**Issue: Port already in use**
- The default port 5000 might be occupied
- Stop the other program, or change the last line of `main.py` to `app.run(debug=True, use_reloader=False, port=5001)`

**Issue: Manual annotation shows "MinIO is not configured"**
- Expected without a MinIO server. Set the `MINIO_*` variables from `.env.example` to connect one

## Docker Deployment

On the BUas server the dashboard ran as a Docker container, deployed with Portainer (see [`docker_compose.yml`](../docker_compose.yml) in the repository root). The Dockerfile is not part of this copy.

* **Entry Point:** `main_docker.py` is configured for the containerized environment (binds to `0.0.0.0` on port `3139`).

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.

---

**Last Updated:** December 2026

**Maintained by:** Ayumi K.
