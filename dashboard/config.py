import os


class Config:
    # PostgreSQL in production (DATABASE_URL). Without it the dashboard uses a
    # local SQLite file (instance/tastelab.db), so it also starts without a
    # database server.
    SQLALCHEMY_DATABASE_URI = os.environ.get("DATABASE_URL", "sqlite:///tastelab.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Always set SECRET_KEY in production; the fallback is for local development only.
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me")

    # The daily MinIO sync needs the sync/ module, which is not part of this
    # portfolio copy. Set SCHEDULER_ENABLED=true to turn it back on.
    SCHEDULER_ENABLED = os.environ.get("SCHEDULER_ENABLED", "false").lower() == "true"
