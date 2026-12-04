"""
MinIO configuration for the TasteLab dashboard.

The connection details come from environment variables, so no credentials
are stored in the code (see .env.example):

    MINIO_ENDPOINT    host:port of the MinIO server, for example localhost:9000
    MINIO_ACCESS_KEY  MinIO access key (user name)
    MINIO_SECRET_KEY  MinIO secret key (password)
    MINIO_SECURE      "true" to connect over HTTPS (default: "false")

Without these variables the dashboard still starts; only manual annotation,
which needs MinIO, is unavailable. The /reid routes in reid_blueprint.py use
MinIO too, but their templates are not part of this copy.
"""

import logging
import os

from minio import Minio

logger = logging.getLogger(__name__)

# Buckets used by the manual annotation and re-identification features
BUCKETS = {
    "RAW_CROPS": "raw-crops",
    "LABELED_DATA": "labeled-data",
    "LABELING_JOBS": "labeling-jobs",
}

_REQUIRED_VARIABLES = ("MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY")


def is_configured():
    """Return True when all MinIO environment variables are set."""
    return all(os.environ.get(name) for name in _REQUIRED_VARIABLES)


def get_minio_client():
    """Create a MinIO client from the environment variables.

    Raises:
        RuntimeError: when MinIO is not configured.
    """
    if not is_configured():
        raise RuntimeError(
            "MinIO is not configured. Set MINIO_ENDPOINT, MINIO_ACCESS_KEY "
            "and MINIO_SECRET_KEY (see .env.example)."
        )
    return Minio(
        os.environ["MINIO_ENDPOINT"],
        access_key=os.environ["MINIO_ACCESS_KEY"],
        secret_key=os.environ["MINIO_SECRET_KEY"],
        secure=os.environ.get("MINIO_SECURE", "false").lower() == "true",
    )


def ensure_buckets(bucket_names):
    """Create the given buckets when they do not exist yet.

    Logs a warning instead of raising when MinIO is not configured or not
    reachable, so pages that do not depend on MinIO keep working.
    """
    if not is_configured():
        logger.warning("MinIO is not configured; skipping bucket check.")
        return
    try:
        client = get_minio_client()
        for name in bucket_names:
            if not client.bucket_exists(name):
                client.make_bucket(name)
    except Exception as exc:  # MinIO unreachable or credentials rejected
        logger.warning("Could not check MinIO buckets %s: %s", bucket_names, exc)
