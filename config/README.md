# Configuration Files

This folder contains the configuration files for deploying the TasteLab Dagster pipeline.

## Files Overview

| File | Purpose |
|------|---------|
| `dagster.yaml` | Dagster instance configuration (storage, run launcher) |
| `workspace.yaml` | Code location configuration (where Dagster finds the pipeline code) |
| `rclone.conf.example` | Example remote storage configuration for MinIO file transfers |

---

## dagster.yaml

Configures how Dagster stores run history and metadata.

**Key settings:**
- `storage`: PostgreSQL connection for persistent run/event storage
- `run_launcher`: DefaultRunLauncher for executing pipeline runs
- `run_coordinator`: QueuedRunCoordinator, so runs wait in a queue

**Environment variables used:**
- `DAGSTER_POSTGRES_USER` / `DAGSTER_POSTGRES_PASSWORD`
- `DAGSTER_POSTGRES_HOST` / `DAGSTER_POSTGRES_DB`

For local development with SQLite, replace the storage block with:
```yaml
storage:
  sqlite:
    base_dir: /opt/dagster/dagster_home/storage
```

---

## workspace.yaml

Tells Dagster where to find the pipeline definitions (assets, jobs, schedules):
```yaml
load_from:
  - python_file: /opt/dagster/app/tastelab_dagster_v5_nemo.py
```

Update the path if you rename the main pipeline file.

---

## rclone.conf

Configures the connection to the MinIO object storage. The pipeline uses an rclone remote called `tastelab`.

1. Copy `rclone.conf.example` to `rclone.conf`.
2. Fill in:
   - `endpoint`: MinIO API URL (for example `http://<minio-host>:9000`)
   - `access_key_id`: MinIO access key
   - `secret_access_key`: MinIO secret key

`rclone.conf` is ignored by git, so real credentials stay out of version control.

**Usage in the pipeline:**
```bash
rclone copy tastelab:bucket-name/path /local/path
rclone copy /local/path tastelab:bucket-name/path
```

---

## Deployment

These files were copied into the pipeline's Docker image during the build (the Dockerfile is not part of this repository):

```dockerfile
COPY dagster.yaml workspace.yaml $DAGSTER_HOME
COPY rclone.conf /root/.config/rclone/rclone.conf
```

The image ran on the BUas server and was managed with Portainer.

---

## Local Development

To run Dagster locally with these configs:

1. Set `DAGSTER_HOME` to a directory containing `dagster.yaml` and `workspace.yaml`
2. Configure rclone: run `rclone config`, or copy your `rclone.conf` to `~/.config/rclone/`
3. Run: `dagster dev -f pipeline/tastelab_dagster_v5_nemo.py`
