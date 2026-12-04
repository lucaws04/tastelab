# TasteLab Dashboard

A Flask web app that shows the output of the TasteLab pipeline to researchers. For every experiment it combines the speech analysis with the tracking of people across the camera feeds.

Project duration: September 1, 2025 to January 23, 2026.

## Why

Researchers used to merge recordings and sensor data by hand and annotate everything themselves, and students had little access to the results. The dashboard puts the processed data of each experiment in one place and lets non-technical researchers explore it.

## Features

- Experiments: an overview with tag and month filters, archive and restore, and a form to add an experiment by hand.
- Experiment page: the AI summary, the first transcript lines with their emotions, an emotion chart, detected questions and action items, a movement heatmap and a timeline slider that replays where each participant was.
- Speech to text: the full transcript with timestamps, the summary, highlights, action items, moments with mixed emotions and the questions people asked.
- Detection and tracking: a heatmap of the four camera zones, time per zone, a participant list with a filter and a timeline.
- Manual annotation: researchers label person crops (human in the loop), so the pipeline can train the re-identification model. This needs a MinIO server and labeling jobs from the pipeline.
- Accounts: sign-up, login and a profile page.

<img src="../docs/visuals/screenshots/experiment-detail.png" alt="Experiment page with heatmap, emotion chart, transcript snippets, questions and action items (synthetic demo data)" width="700">

The screenshot uses the synthetic demo data from `seed_demo_data.py`.

## Original hosting

During the project the dashboard ran on a private BUas server. Because it handles sensitive research data, it was only reachable from the BUas campus network or through the BUas VPN. This portfolio copy runs locally (see [Getting started](#getting-started)).

## Data sync

In the original setup, an ETL module (`sync/`) fetched the pipeline results from MinIO and loaded them into PostgreSQL, every 24 hours and whenever someone pressed the Sync Data button.

That module is not part of this copy, because it depended on the private BUas MinIO server. The Sync Data button therefore shows an error, and the daily sync is off (`SCHEDULER_ENABLED=false`). Use the demo data instead.

## Getting started

You need Python 3.9 or newer (tested with 3.11) and Git. PostgreSQL is optional; without it the dashboard uses a local SQLite file.

1. Clone the repository and go to the dashboard folder:
   ```bash
   git clone https://github.com/lucaws04/tastelab.git
   cd tastelab/dashboard
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
   ```

3. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Optionally, load the demo data. This creates the account `demo@example.com` (password `demo1234`) and five made-up experiments with transcripts, emotions and tracking data:
   ```bash
   python seed_demo_data.py
   ```
   Running it again replaces the demo experiments and leaves other data alone.

5. Start the app:
   ```bash
   python main.py
   ```
   It runs at `http://127.0.0.1:5000/`. Log in with the demo account or create your own via Sign up. The database tables are created on the first start.

### Configuration

All settings come from environment variables, listed in [`.env.example`](.env.example). Without them the dashboard uses a local SQLite database (`instance/tastelab.db`) and a development secret key.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///tastelab.db` | Database connection, for example `postgresql://username:password@localhost:5432/tastelab` |
| `SECRET_KEY` | development key | Flask session key; always set it in production |
| `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_SECURE` | not set | MinIO connection, needed for manual annotation |
| `SCHEDULER_ENABLED` | `false` | Daily MinIO sync (needs the `sync/` module) |

## Project structure

```
dashboard/
├── docs/                         # Documentation
│   ├── README.md                 # Documentation guide
│   ├── researcher_manual.md      # Manual for researchers
│   └── Technical_report_dashboard.pdf
│
├── static/                       # CSS and images
│   ├── css/                      # One stylesheet per page plus base.css, and a README
│   └── images/                   # 404.jpg, 500.jpg, buas.gif and a README
│
├── templates/                    # Jinja2 HTML templates and a README
│
├── .env.example                  # Environment variables
├── auth.py                       # Login, sign-up and logout
├── config.py                     # Configuration settings
├── db_names.py                   # Table and column names
├── main.py                       # Flask app for local use
├── main_docker.py                # Entry point that was used in the Docker image
├── minio_config.py               # MinIO client and buckets
├── models.py                     # Database models
├── reid_blueprint.py             # Re-identification labeling routes (kept for reference)
├── seed_demo_data.py             # Fills the database with synthetic demo data
├── views.py                      # Page and API routes
├── requirements.txt              # Python packages
└── LICENSE
```

## Code organisation

- `views.py` holds the routes for the pages and the JSON API (for example `/experiments`, `/speech-to-text` and `/api/experiment/<id>/tracking_data`) and passes the data to the templates.
- `models.py` defines the database schema with SQLAlchemy: users, experiments, the NLP analysis with its transcript segments, keywords and questions, and the tracking analysis.
- `db_names.py` keeps all table and column names in one place, which makes schema changes safer.
- `minio_config.py` creates the MinIO client from the environment variables and defines the buckets for manual annotation.
- `reid_blueprint.py` contains labeling routes under `/reid`. Their templates are not part of this copy, so these routes are not linked in the app.

The folders `docs/`, `static/` and `templates/` each have their own README.

## Dependencies

The main packages are Flask 3.1.2, Flask-Login 0.6.3, Flask-SQLAlchemy 3.1.1, Flask-APScheduler 1.13.1 and the MinIO client 7.2.20. See [`requirements.txt`](requirements.txt) for the full list.

## Development

`python main.py` runs the app in debug mode. The auto-reloader is off (`use_reloader=False`), so restart the app after you change the code.

## Troubleshooting

- `python: command not found`: check that Python is installed and on your PATH, or try `python3`.
- `pip: command not found`: use `python -m pip` instead.
- Port 5000 is already in use: stop the other program, or change the last line of `main.py` to `app.run(debug=True, use_reloader=False, port=5001)`.
- Manual annotation says "MinIO is not configured": that is expected without a MinIO server. Set the `MINIO_*` variables from `.env.example` to connect one.

## Docker deployment

On the BUas server the dashboard ran as a Docker container managed with Portainer (see [`docker_compose.yml`](../docker_compose.yml) in the repository root). The Dockerfile is not part of this copy. `main_docker.py` was the entry point inside the container. It listens on `0.0.0.0` port `3139` and uses its own SQLite settings instead of `config.py`.

## License

Distributed under the MIT License. See [LICENSE](LICENSE).

---

Last updated: December 2026

Developed by: Ayumi K.
