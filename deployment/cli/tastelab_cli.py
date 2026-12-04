#!/usr/bin/env python3
"""
TasteLab Video Session Organizer CLI
Organizes experiment videos into structured sessions
"""

import json
import logging
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import click

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

RCLONE_MISSING = (
    "rclone is not installed or not on PATH. "
    "Use --no-download --no-upload to work without MinIO."
)


class VideoProcessor:
    def __init__(self, input_path, output_path, config_path):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.config_path = Path(config_path)
        self.processed_files = self.load_processed_files()

    def download_from_minio(self, remote_path, local_path):
        """Download files from MinIO using rclone"""
        try:
            result = subprocess.run(
                ["rclone", "copy", f"tastelab:{remote_path}", local_path, "--progress"],
                capture_output=True,
                text=True,
                check=True,
            )
            logger.info(f"✓ Downloaded: tastelab:{remote_path} → {local_path}")
            if result.stdout:
                logger.debug(result.stdout)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"✗ Download failed: {e.stderr}")
            return False
        except FileNotFoundError:
            logger.error(RCLONE_MISSING)
            return False

    def download_new_videos(self, remote_bucket="tastelab-videos/"):
        """Download only new videos from MinIO that haven't been processed yet"""
        logger.info(f"📥 Checking MinIO for new videos in '{remote_bucket}'...")

        try:
            # List files in MinIO
            result = subprocess.run(
                ["rclone", "ls", f"tastelab:{remote_bucket}"],
                capture_output=True,
                text=True,
                check=True,
            )

            if not result.stdout.strip():
                logger.info("No files found in MinIO bucket")
                return 0

            # Parse rclone output
            download_count = 0
            for line in result.stdout.strip().split("\n"):
                if line:
                    parts = line.split(maxsplit=1)
                    if len(parts) == 2:
                        size, filename = parts

                        # Skip if already processed
                        if filename in self.processed_files:
                            logger.debug(f"Skipping already processed: {filename}")
                            continue

                        # Check if file already exists locally
                        local_file = self.input_path / filename
                        if local_file.exists():
                            logger.debug(f"File already exists locally: {filename}")
                            continue

                        # Download new file
                        logger.info(f"📥 Downloading: {filename} ({size} bytes)")
                        if self.download_from_minio(
                            f"{remote_bucket}{filename}", str(self.input_path)
                        ):
                            download_count += 1

            return download_count

        except subprocess.CalledProcessError as e:
            logger.error(f"✗ Failed to list MinIO files: {e.stderr}")
            return 0
        except FileNotFoundError:
            logger.error(RCLONE_MISSING)
            return 0

    def upload_to_minio(self, local_path, remote_path):
        """Upload files to MinIO using rclone"""
        try:
            # Run rclone command
            result = subprocess.run(
                ["rclone", "copy", local_path, f"tastelab:{remote_path}", "--progress"],
                capture_output=True,
                text=True,
                check=True,
            )
            logger.info(f"✓ Uploaded: {local_path} → tastelab:{remote_path}")
            if result.stdout:
                logger.debug(result.stdout)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"✗ Upload failed: {e.stderr}")
            return False
        except FileNotFoundError:
            logger.error(RCLONE_MISSING)
            return False

    def upload_processed_session(
        self, session_folder, remote_bucket="tastelab-videos-sorted/"
    ):
        """Upload a processed session folder to MinIO"""
        session_name = session_folder.name
        date_folder = session_folder.parent.name
        remote_path = f"{remote_bucket}{date_folder}/{session_name}/"

        logger.info(f"📤 Uploading session: {date_folder}/{session_name}")

        # Upload entire session folder
        if self.upload_to_minio(str(session_folder), remote_path):
            logger.info(f"✅ Session uploaded to: tastelab:{remote_path}")
            return True
        else:
            logger.error(f"❌ Failed to upload session: {session_name}")
            return False

    def load_processed_files(self):
        """Load list of already processed files"""
        processed_file = self.config_path / "processed.json"
        if processed_file.exists():
            with open(processed_file, "r") as f:
                return set(json.load(f))
        return set()

    def save_processed_files(self):
        """Save list of processed files"""
        processed_file = self.config_path / "processed.json"
        with open(processed_file, "w") as f:
            json.dump(list(self.processed_files), f, indent=2)

    def extract_video_info(self, filename):
        """
        Extract info from TasteLab filename format
        Example: "Prototype 3-3x PTZ Cameras-video3-202405081501.mp4"
        """
        name = filename.stem  # Remove .mp4

        # Pattern: [Experiment]-[Camera]-video[#]-[timestamp]
        pattern = r"^(.*?)-(.*?)-video(\d+)-(\d{12})$"
        match = re.match(pattern, name)

        if match:
            timestamp_str = match.group(4)
            # Parse timestamp: 202405081501 → 2024-05-08 15:01
            dt = datetime.strptime(timestamp_str, "%Y%m%d%H%M")

            return {
                "experiment_name": match.group(1),
                "camera_type": match.group(2),
                "video_number": int(match.group(3)),
                "timestamp": timestamp_str,
                "datetime": dt,
                "filename": filename.name,
            }
        return None

    def group_into_sessions(self, video_files):
        """Group videos by timestamp"""
        sessions = {}

        for video_file in video_files:
            # Skip if already processed
            if video_file.name in self.processed_files:
                logger.debug(f"Skipping already processed: {video_file.name}")
                continue

            video_info = self.extract_video_info(video_file)
            if video_info:
                session_key = video_info["timestamp"]

                if session_key not in sessions:
                    sessions[session_key] = {
                        "timestamp": video_info["datetime"],
                        "experiment_name": video_info["experiment_name"],
                        "videos": [],
                    }

                sessions[session_key]["videos"].append(
                    {"path": video_file, "info": video_info}
                )

        return sessions

    def process_session(self, session_id, session_data, dry_run=False):
        """Process a single session"""
        timestamp = session_data["timestamp"]
        experiment_name = session_data["experiment_name"]

        # Create session folder name
        safe_name = re.sub(r"[^\w\s-]", "", experiment_name).strip().replace(" ", "_")
        session_folder_name = f"session_{timestamp.strftime('%H%M')}_{safe_name}"

        # Create date-based folder structure
        date_folder = self.output_path / timestamp.strftime("%Y-%m-%d")
        session_folder = date_folder / session_folder_name

        if not dry_run:
            session_folder.mkdir(parents=True, exist_ok=True)

        # Process each video
        metadata = {
            "session_id": session_id,
            "experiment_name": experiment_name,
            "timestamp": timestamp.isoformat(),
            "video_count": len(session_data["videos"]),
            "videos": [],
        }

        for video in session_data["videos"]:
            video_path = video["path"]
            video_info = video["info"]

            # Create new filename
            camera_name = video_info["camera_type"].replace(" ", "_").lower()
            new_filename = f"{camera_name}_video{video_info['video_number']}.mp4"
            new_path = session_folder / new_filename

            if not dry_run:
                # Move the file into the session folder
                logger.info(f"Moving {video_path.name} → {new_path}")
                shutil.move(video_path, new_path)
                self.processed_files.add(video_path.name)
            else:
                logger.info(f"Would move {video_path.name} → {new_path}")

            metadata["videos"].append(
                {
                    "original_filename": video_info["filename"],
                    "new_filename": new_filename,
                    "camera_type": video_info["camera_type"],
                    "video_number": video_info["video_number"],
                }
            )

        # Save metadata
        if not dry_run:
            metadata_file = session_folder / "metadata.json"
            with open(metadata_file, "w") as f:
                json.dump(metadata, f, indent=2)

            self.save_processed_files()

        return metadata


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """TasteLab Video Session Organizer"""


@cli.command()
@click.option(
    "--input",
    "-i",
    type=click.Path(exists=True),
    default=".",
    help="Input directory with video files",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default=None,
    help="Output directory for organized sessions (default: input/sessions)",
)
def init(input, output):
    """Initialize TasteLab processing for a directory"""
    input_path = Path(input).resolve()
    output_path = Path(output).resolve() if output else input_path / "sessions"

    # Create config directory in user's home
    home_config = Path.home() / ".tastelab"
    home_config.mkdir(exist_ok=True)

    # Also create local config for backwards compatibility
    local_config = input_path / ".tastelab"
    local_config.mkdir(exist_ok=True)

    # Create config file
    config = {
        "version": "0.1.0",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "created_at": datetime.now().isoformat(),
    }

    # Save to both locations
    for config_dir in [home_config, local_config]:
        config_file = config_dir / "config.json"
        with open(config_file, "w") as f:
            json.dump(config, f, indent=2)

    # Create output directory
    output_path.mkdir(exist_ok=True)

    click.echo("✅ Initialized TasteLab processing")
    click.echo(f"   Input:  {input_path}")
    click.echo(f"   Output: {output_path}")
    click.echo(f"   Config: {home_config / 'config.json'}")


@cli.command()
@click.option(
    "--input",
    "-i",
    type=click.Path(exists=True),
    default=None,
    help="Input directory with video files",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default=None,
    help="Output directory for organized sessions",
)
@click.option("--dry-run", is_flag=True, help="Preview without making changes")
@click.option(
    "--download/--no-download",
    default=True,
    help="Download new videos from MinIO before processing",
)
@click.option(
    "--bucket",
    default="tastelab-videos/",
    help="MinIO bucket to download from (default: tastelab-videos/)",
)
@click.option(
    "--upload/--no-upload",
    default=True,
    help="Upload processed sessions to MinIO after organizing",
)
@click.option(
    "--upload-bucket",
    default="tastelab-videos-sorted/",
    help="MinIO bucket to upload to (default: tastelab-videos-sorted/)",
)
def process(input, output, dry_run, download, bucket, upload, upload_bucket):
    """Process videos and organize into sessions"""
    # Try to load saved config first
    config = None
    home_config = Path.home() / ".tastelab" / "config.json"

    if not input and home_config.exists():
        # Load from saved config
        with open(home_config, "r") as f:
            config = json.load(f)
        input_path = Path(config["input_path"])
        output_path = Path(config["output_path"])
        click.echo(f"📁 Using saved config from {home_config}")
    else:
        # Use provided paths or defaults
        input_path = Path(input).resolve() if input else Path.cwd()
        output_path = Path(output).resolve() if output else input_path / "sessions"

    # Check for local config directory
    config_path = input_path / ".tastelab"
    if not config_path.exists():
        config_path = Path.home() / ".tastelab"
        if not config_path.exists():
            click.echo("❌ Not initialized! Run: tastelab init --input /path/to/videos")
            return

    if dry_run:
        click.echo("🔍 DRY RUN MODE - No files will be moved")

    # Initialize processor
    processor = VideoProcessor(input_path, output_path, config_path)

    # Download new videos from MinIO if enabled
    if download and not dry_run:
        click.echo(f"☁️  Checking MinIO bucket: {bucket}")
        downloaded = processor.download_new_videos(bucket)
        if downloaded > 0:
            click.echo(f"✅ Downloaded {downloaded} new video(s) from MinIO")
        else:
            click.echo("ℹ️  No new videos to download")
    elif download and dry_run:
        click.echo("⏭️  Skipping MinIO download (dry-run mode)")

    # Find all MP4 files
    video_files = [
        f for f in input_path.iterdir() if f.suffix.lower() == ".mp4" and f.is_file()
    ]
    click.echo(f"📹 Found {len(video_files)} video files in {input_path}")

    # Group into sessions
    sessions = processor.group_into_sessions(video_files)
    click.echo(f"📦 Identified {len(sessions)} sessions")

    # Track processed session folders for upload
    processed_session_folders = []

    # Process each session
    for session_id, session_data in sessions.items():
        experiment = session_data["experiment_name"]
        video_count = len(session_data["videos"])
        click.echo(f"\n🎬 Processing session: {experiment} ({video_count} videos)")

        metadata = processor.process_session(session_id, session_data, dry_run)

        if not dry_run:
            click.echo(f"   ✅ Created session in {metadata['timestamp'][:10]}/")

        # Construct the session folder path for upload (also counted in dry-run mode)
        timestamp = session_data["timestamp"]
        safe_name = re.sub(r"[^\w\s-]", "", experiment).strip().replace(" ", "_")
        session_folder_name = f"session_{timestamp.strftime('%H%M')}_{safe_name}"
        date_folder = output_path / timestamp.strftime("%Y-%m-%d")
        session_folder = date_folder / session_folder_name

        processed_session_folders.append(session_folder)

    # Upload processed sessions to MinIO if enabled
    if upload and not dry_run and processed_session_folders:
        click.echo(
            f"\n☁️  Uploading processed sessions to MinIO bucket: {upload_bucket}"
        )
        uploaded_count = 0
        failed_count = 0

        for session_folder in processed_session_folders:
            if processor.upload_processed_session(session_folder, upload_bucket):
                uploaded_count += 1
            else:
                failed_count += 1

        if uploaded_count > 0:
            click.echo(f"✅ Uploaded {uploaded_count} session(s) to MinIO")
        if failed_count > 0:
            click.echo(f"⚠️  Failed to upload {failed_count} session(s)")
    elif upload and dry_run:
        click.echo(
            "\n⏭️  Would upload "
            f"{len(processed_session_folders)} session(s) to MinIO (dry-run mode)"
        )

    if not dry_run:
        click.echo(f"\n✨ Processing complete! Organized {len(sessions)} sessions")
        click.echo(f"   Output: {output_path}")
        if upload and processed_session_folders:
            click.echo(f"   MinIO: tastelab:{upload_bucket}")
    else:
        click.echo(f"\n✨ Dry run complete. Would organize {len(sessions)} sessions")


@cli.command()
@click.option(
    "--input",
    "-i",
    type=click.Path(exists=True),
    default=".",
    help="Input directory with video files",
)
def status(input):
    """Check processing status"""
    input_path = Path(input).resolve()
    config_path = input_path / ".tastelab"

    # Check if initialized
    if not config_path.exists():
        click.echo("❌ Not initialized. Run: tastelab init")
        return

    # Load config
    config_file = config_path / "config.json"
    with open(config_file, "r") as f:
        config = json.load(f)

    # Load processed files
    processed_file = config_path / "processed.json"
    if processed_file.exists():
        with open(processed_file, "r") as f:
            processed = json.load(f)
    else:
        processed = []

    # Find video files
    video_files = [
        f for f in input_path.iterdir() if f.suffix.lower() == ".mp4" and f.is_file()
    ]
    unprocessed = [f for f in video_files if f.name not in processed]

    click.echo("📊 Status Report")
    click.echo(f"   Config version: {config['version']}")
    click.echo(f"   Input path:     {config['input_path']}")
    click.echo(f"   Output path:    {config['output_path']}")
    click.echo(f"   Total videos:   {len(video_files)}")
    click.echo(f"   Processed:      {len(processed)}")
    click.echo(f"   Unprocessed:    {len(unprocessed)}")


@cli.command()
@click.option(
    "--output", "-o", type=click.Path(), default="./sessions", help="Sessions directory"
)
def export(output):
    """Export session data for dashboard"""
    output_path = Path(output).resolve()

    # Collect all metadata files
    metadata_files = output_path.glob("**/metadata.json")

    export_data = {"export_date": datetime.now().isoformat(), "sessions": []}

    for metadata_file in metadata_files:
        with open(metadata_file, "r") as f:
            session_data = json.load(f)
            export_data["sessions"].append(session_data)

    # Sort by timestamp
    export_data["sessions"].sort(key=lambda x: x["timestamp"])

    # Save export
    export_file = output_path / "dashboard_export.json"
    with open(export_file, "w") as f:
        json.dump(export_data, f, indent=2)

    click.echo(f"📤 Exported {len(export_data['sessions'])} sessions")
    click.echo(f"   File: {export_file}")


if __name__ == "__main__":
    cli()
