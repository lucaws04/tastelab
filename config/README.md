# Configuration files

This folder holds the configuration for deploying the TasteLab Dagster pipeline.

| File | Purpose |
|------|---------|
| `dagster.yaml` | Dagster instance configuration: storage, run launcher and run coordinator |
| `workspace.yaml` | Tells Dagster where the pipeline code is |
| `rclone.conf.example` | Example rclone configuration for file transfers to and from MinIO |

## dagster.yaml

Stores the run history and event logs in PostgreSQL. Runs start through the `DefaultRunLauncher` and wait in a queue (`QueuedRunCoordinator`).

The database connection comes from four environment variables: `DAGSTER_POSTGRES_USER`, `DAGSTER_POSTGRES_PASSWORD`, `DAGSTER_POSTGRES_HOST` and `DAGSTER_POSTGRES_DB`.

For local development with SQLite, replace the storage block with:

```yaml
storage:
  sqlite:
    base_dir: /opt/dagster/dagster_home/storage
```

## workspace.yaml

Points Dagster to the file with the assets, jobs and schedules:

```yaml
load_from:
  - python_file: /opt/dagster/app/tastelab_dagster_v5_nemo.py
```

Update the path if you rename the pipeline file. `dagster dev -f <file>` loads the file you pass and ignores `workspace.yaml`.

## rclone.conf

The pipeline reaches MinIO through an rclone remote called `tastelab`.

1. Copy `rclone.conf.example` to `rclone.conf`.
2. Fill in the MinIO URL (`endpoint`, for example `http://<minio-host>:9000`), the access key (`access_key_id`) and the secret key (`secret_access_key`).

`rclone.conf` is ignored by git, so real credentials stay out of the repository.

The pipeline uses the remote like this:

```bash
rclone copy tastelab:bucket-name/path /local/path
rclone copy /local/path tastelab:bucket-name/path
```

## Deployment

During the build, these files were copied into the pipeline's Docker image (the Dockerfile is not part of this repository):

```dockerfile
COPY dagster.yaml workspace.yaml $DAGSTER_HOME
COPY rclone.conf /root/.config/rclone/rclone.conf
```

The image ran on the BUas server and was managed with Portainer.

## Local development

1. Set `DAGSTER_HOME` to a folder that contains `dagster.yaml` and `workspace.yaml`.
2. Configure rclone with `rclone config`, or copy your `rclone.conf` to `~/.config/rclone/`.
3. Run `dagster dev -f pipeline/tastelab_dagster_v5_nemo.py`.
