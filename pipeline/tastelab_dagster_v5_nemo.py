# ----------------------------------------------------------------------
# tastelab_dagster_v5_nemo.py
# ----------------------------------------------------------------------

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests
from dagster import (
    DefaultSensorStatus,
    Definitions,
    Field,
    RunRequest,
    SkipReason,
    asset,
    job,
    schedule,
    sensor,
)
from ultralytics import YOLO

sys.path.insert(0, "/opt/dagster/app")
sys.path.insert(0, str(Path(__file__).parent))


try:
    from autolabel import run_tracking

    AUTOLABEL_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Autolabel not available: {e}")
    AUTOLABEL_AVAILABLE = False

try:
    from train import run_training

    TRAINING_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Training not available: {e}")
    TRAINING_AVAILABLE = False

try:
    from inference2 import aggregate_inference_results, run_inference

    INFERENCE_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Inference not available: {e}")
    INFERENCE_AVAILABLE = False

try:
    from pre_validation_2 import run_validation

    PRE_VALIDATION_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Pre-validation not available: {e}")
    PRE_VALIDATION_AVAILABLE = False

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

MINIO_REMOTE = "tastelab"
WHISPER_API_URL = os.getenv("WHISPER_API_URL", "http://127.0.0.1:8000")
MINIO_VIDEOS_BUCKET = "tastelab:tastelab-videos/"
MINIO_SORTED_BUCKET = "tastelab:tastelab-videos-sorted/"
FLASK_URL = os.getenv("FLASK_URL", "http://localhost:5000")


# ----------------------------------------------------------------------
# Helpers Functions
# ----------------------------------------------------------------------


def list_remote(remote_path):
    """List files in remote MinIO path"""
    try:
        result = subprocess.run(
            ["rclone", "ls", remote_path], capture_output=True, text=True, check=True
        )
        return result.stdout.strip().splitlines()
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to list files: {e.stderr}")
        return []


def process_single_video_tracking(args):
    video_path, output_dir, camera_idx, gpu_id = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    try:
        camera_name = f"camera_{camera_idx + 1}"
        camera_output_dir = Path(output_dir) / camera_name
        camera_output_dir.mkdir(parents=True, exist_ok=True)

        print(f"[DEBUG] Processing {Path(video_path).name} on GPU {gpu_id}")
        print(f"[DEBUG] Output dir: {camera_output_dir}")

        run_tracking([video_path], output_dir=str(output_dir), camera_name=camera_name)

        # List what was created
        print(f"[DEBUG] Contents: {list(camera_output_dir.iterdir())}")

        track_ids = []
        for track_dir in camera_output_dir.iterdir():
            if track_dir.is_dir() and track_dir.name.startswith("id_"):
                track_ids.append(track_dir.name)
                print(f"[DEBUG] Found track: {track_dir.name}")

        return {
            "success": True,
            "video_path": video_path,
            "camera_name": camera_name,
            "track_ids": track_ids,
            "num_tracks": len(track_ids),
        }

    except Exception as e:
        print(f"[DEBUG] Error: {e}")
        import traceback as tb

        print(f"[DEBUG] Traceback: {tb.format_exc()}")
        return {
            "success": False,
            "video_path": video_path,
            "camera_name": f"camera_{camera_idx + 1}",
            "error": str(e),
            "traceback": tb.format_exc(),
        }


def rclone_copy_fast(src, dest):
    """Run rclone copy with parallel transfers"""
    try:
        result = subprocess.run(
            [
                "rclone",
                "copy",
                src,
                dest,
                "--transfers",
                "16",
                "--checkers",
                "32",
                "--fast-list",
                "--progress",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        logger.info(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Rclone failed: {e.stderr}")
        return False


# ----------------------------------------------------------------------
# Video processing logic
# ----------------------------------------------------------------------


class VideoProcessor:
    def __init__(self, input_path, output_path, config_path, enable_filtering=True):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.config_path = Path(config_path)
        self.enable_filtering = enable_filtering
        self.processed_files = self.load_processed_files()

    def get_video_duration(self, video_path):
        """Get video duration using ffprobe"""
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            return float(result.stdout.strip())
        except Exception as e:
            logger.warning(f"Could not get duration for {video_path}: {e}")
            return 0.0

    def load_processed_files(self):
        processed_file = self.config_path / "processed.json"
        if processed_file.exists():
            with open(processed_file, "r") as f:
                return set(json.load(f))
        return set()

    def save_processed_files(self):
        processed_file = self.config_path / "processed.json"
        with open(processed_file, "w") as f:
            json.dump(list(self.processed_files), f, indent=2)

    def extract_video_info(self, filename):
        """Extract info from TasteLab filename"""
        name = filename.stem
        pattern = r"^(.*?)-(.*?)-video(\d+)-(\d{12})$"
        match = re.match(pattern, name)
        if match:
            timestamp_str = match.group(4)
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
            if video_file.name in self.processed_files:
                continue
            info = self.extract_video_info(video_file)
            if not info:
                continue
            session_key = info["timestamp"]
            if session_key not in sessions:
                sessions[session_key] = {
                    "timestamp": info["datetime"],
                    "experiment_name": info["experiment_name"],
                    "videos": [],
                }
            sessions[session_key]["videos"].append({"path": video_file, "info": info})
        return sessions

    def process_session(self, session_id, session_data, log_func=None):
        # Use provided logger or fallback to module logger
        log = log_func if log_func else logger.info

        timestamp = session_data["timestamp"]
        experiment = session_data["experiment_name"]
        safe_name = re.sub(r"[^\w\s-]", "", experiment).strip().replace(" ", "_")
        session_folder_name = f"{safe_name}_{timestamp.strftime('%H%M')}"

        date_folder = self.output_path / timestamp.strftime("%Y-%m-%d")
        session_folder = date_folder / session_folder_name
        session_folder.mkdir(parents=True, exist_ok=True)

        EXCLUDED_PATTERNS = ["Part 2-video2-", "Cameras-video3-"]

        log(f"\n{'='*60}")
        log(
            f"{'FILTERING' if self.enable_filtering else 'PROCESSING'} VIDEOS FOR SESSION: {session_folder_name}"
        )
        log(f"Total videos in session: {len(session_data['videos'])}")
        log(f"Exclusion patterns: {EXCLUDED_PATTERNS}")
        log(f"{'='*60}")

        excluded_videos = []

        if self.enable_filtering:
            filtered_videos = []

            for video in session_data["videos"]:
                video_path = video["path"]
                video_stem = video_path.stem

                should_exclude = any(
                    pattern in video_stem for pattern in EXCLUDED_PATTERNS
                )

                if should_exclude:
                    log(f"  ⊘ EXCLUDING {video_path.name}")
                    excluded_videos.append(video_path.name)

                    # Mark excluded files as processed so they never loop
                    self.processed_files.add(video_path.name)
                    self.save_processed_files()
                else:
                    filtered_videos.append(video)

            log(
                f"Filtering enabled → kept {len(filtered_videos)} / {len(session_data['videos'])}"
            )

        else:
            # Filtering disabled → process everything
            filtered_videos = list(session_data["videos"])
            log(f"Filtering disabled → processing all {len(filtered_videos)} videos")

        log(f"\n{'='*60}")
        log(f"FILTERING RESULTS:")
        log(f"  Original: {len(session_data['videos'])} videos")
        log(f"  Kept: {len(filtered_videos)} videos")
        log(f"  Excluded: {len(excluded_videos)} videos")
        if excluded_videos:
            log(f"  Excluded files:")
            for ex in excluded_videos:
                log(f"    - {ex}")
        log(f"{'='*60}\n")

        metadata = {
            "session_id": session_id,
            "experiment_name": experiment,
            "timestamp": timestamp.isoformat(),
            "video_count": len(filtered_videos),
            "videos": [],
        }

        log(f"Processing {len(filtered_videos)} videos:")
        for video in filtered_videos:
            video_path = video["path"]
            info = video["info"]
            camera_name = info["camera_type"].replace(" ", "_").lower()
            new_filename = f"{camera_name}_video{info['video_number']}.mp4"
            new_path = session_folder / new_filename

            log(f"  → Moving: {video_path.name} → {new_filename}")

            duration = self.get_video_duration(video_path)

            self.processed_files.add(video_path.name)
            self.save_processed_files()
            shutil.move(video_path, new_path)

            metadata["videos"].append(
                {
                    "original_filename": info["filename"],
                    "new_filename": new_filename,
                    "camera_type": info["camera_type"],
                    "video_number": info["video_number"],
                    "duration_seconds": duration,
                }
            )

        with open(session_folder / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        log(f"\n✓ Session processing complete:")
        log(f"  Videos in metadata.json: {len(metadata['videos'])}")
        log(f"  Session folder: {session_folder}")

        self.save_processed_files()
        return session_folder


class TranscriptionProcessor:
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        self.processed_videos = self.load_processed_videos()

    def load_processed_videos(self):
        processed_file = self.config_path / "transcription_processed.json"
        if processed_file.exists():
            with open(processed_file, "r") as f:
                return set(json.load(f))
        return set()

    def save_processed_videos(self):
        processed_file = self.config_path / "transcription_processed.json"
        with open(processed_file, "w") as f:
            json.dump(list(self.processed_videos), f, indent=2)

    def mark_video_processed(self, video_path):
        self.processed_videos.add(str(video_path))
        self.save_processed_videos()

    def is_video_processed(self, video_path):
        return str(video_path) in self.processed_videos


class NLPProcessor:
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        self.processed_sessions = self.load_processed_sessions()

    def load_processed_sessions(self):
        """Load sessions that have already been NLP processed"""
        processed_file = self.config_path / "nlp_processed.json"
        if processed_file.exists():
            with open(processed_file, "r") as f:
                return set(json.load(f))
        return set()

    def save_processed_sessions(self):
        """Save processed sessions list"""
        processed_file = self.config_path / "nlp_processed.json"
        with open(processed_file, "w") as f:
            json.dump(list(self.processed_sessions), f, indent=2)

    def mark_session_processed(self, session_folder):
        """Mark a session as processed"""
        self.processed_sessions.add(str(session_folder))
        self.save_processed_sessions()

    def is_session_processed(self, session_folder):
        """Check if session has been processed"""
        return str(session_folder) in self.processed_sessions


class CVProcessor:
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        self.processed_sessions = self.load_processed_sessions()

    def load_processed_sessions(self):
        processed_file = self.config_path / "cv_processed.json"
        if processed_file.exists():
            with open(processed_file, "r") as f:
                return set(json.load(f))
        return set()

    def save_processed_sessions(self):
        processed_file = self.config_path / "cv_processed.json"
        with open(processed_file, "w") as f:
            json.dump(list(self.processed_sessions), f, indent=2)

    def mark_session_processed(self, session_path):
        self.processed_sessions.add(str(session_path))
        self.save_processed_sessions()

    def is_session_processed(self, session_path):
        return str(session_path) in self.processed_sessions


# ----------------------------------------------------------------------
# VIDEO PROCESSING ASSETS
# ----------------------------------------------------------------------


@asset
def download_raw_videos(context) -> str:
    """Download raw videos from MinIO after they've been uploaded"""
    local_download = Path("/opt/dagster/data/downloaded_videos")
    local_download.mkdir(exist_ok=True)
    remote_raw_bucket = f"{MINIO_REMOTE}:tastelab-videos/"

    context.log.info("Downloading raw videos from MinIO...")
    success = rclone_copy_fast(remote_raw_bucket, str(local_download))
    if success:
        video_count = len(
            [f for f in local_download.iterdir() if f.suffix.lower() == ".mp4"]
        )
        context.log.info(f"Downloaded {video_count} raw videos")
    else:
        context.log.warning("Download failed or no new files.")
    return str(local_download)


@asset
def group_and_process_sessions(context, download_raw_videos: str):
    """Group and organize videos into sessions using Sorting logic"""
    input_path = Path(download_raw_videos)
    output_path = Path("/opt/dagster/data/sessions")
    config_path = Path("/opt/dagster/data/.tastelab")
    config_path.mkdir(exist_ok=True)
    output_path.mkdir(exist_ok=True)

    processor = VideoProcessor(input_path, output_path, config_path)
    video_files = [f for f in input_path.iterdir() if f.suffix.lower() == ".mp4"]
    sessions = processor.group_into_sessions(video_files)

    context.log.info(f"Found {len(sessions)} sessions to process")

    processed_folders = []
    for session_id, session_data in sessions.items():
        folder = processor.process_session(
            session_id, session_data, log_func=context.log.info
        )  # ← ADD log_func
        processed_folders.append(str(folder))
        context.log.info(f"Processed session: {folder}")

    return processed_folders


@asset
def validate_sessions(context, session_folders: list):
    """Validate sessions but always allow pipeline to continue"""
    context.log.info(f"=== VALIDATION STARTING ===")
    context.log.info(f"Received {len(session_folders)} session folders to validate")

    if not PRE_VALIDATION_AVAILABLE:
        context.log.warning("Pre-validation module not available - skipping validation")
        return session_folders

    validated_sessions = []
    failed_sessions = []

    for session_folder_str in session_folders:
        session_folder = Path(session_folder_str)

        context.log.info(f"--- Validating: {session_folder.name} ---")
        context.log.info(f"  Path: {session_folder}")
        context.log.info(f"  Exists: {session_folder.exists()}")

        if not session_folder.exists():
            context.log.error(f"  Session folder does not exist!")
            # Still add it to the list to continue pipeline
            validated_sessions.append(session_folder_str)
            failed_sessions.append(session_folder.name)
            continue

        # Run validation
        result = run_validation(session_folder, context)

        # Check if report was created
        report_path = session_folder / "pre_validation_report.json"
        context.log.info(f"  Report path: {report_path}")
        context.log.info(f"  Report exists: {report_path.exists()}")

        # Log result
        score = result.get("overall_score", 0)
        proceed = result.get("proceed_to_processing", False)

        if proceed:
            context.log.info(f"  ✓ PASSED - Score: {score}")
        else:
            context.log.warning(f"  ✗ FAILED - Score: {score}")
            failed_sessions.append(session_folder.name)

        # Always add to validated list (continue pipeline regardless)
        validated_sessions.append(session_folder_str)

    # Summary
    context.log.info(f"=== VALIDATION COMPLETE ===")
    context.log.info(f"Total sessions: {len(session_folders)}")
    context.log.info(
        f"Passed validation: {len(session_folders) - len(failed_sessions)}"
    )
    context.log.info(f"Failed validation: {len(failed_sessions)}")

    if failed_sessions:
        context.log.warning(f"Failed sessions: {', '.join(failed_sessions)}")

    # Always return all sessions - never raise exception
    return validated_sessions


@asset
def upload_sorted_videos(context, session_folders: list):
    """Upload sorted/renamed videos to MinIO sorted bucket"""
    remote_sorted_bucket = f"{MINIO_REMOTE}:tastelab-videos-sorted/"
    uploaded = 0

    context.log.info(f"Uploading {len(session_folders)} sorted sessions to MinIO...")

    for session_folder_str in session_folders:
        session_folder = Path(session_folder_str)
        session_name = session_folder.name
        date_folder = session_folder.parent.name

        remote_path = f"{remote_sorted_bucket}{date_folder}/{session_name}/"

        context.log.info(f"  → Uploading {date_folder}/{session_name}")

        # Log video files being uploaded
        video_files = [
            f
            for f in session_folder.iterdir()
            if f.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
        ]
        context.log.info(f"    Video files to upload ({len(video_files)}):")
        for video in sorted(video_files):
            context.log.info(f"      - {video.name}")

        try:
            result = subprocess.run(
                ["rclone", "copy", str(session_folder), remote_path, "--progress"],
                capture_output=True,
                text=True,
                check=True,
            )
            context.log.info(f"    ✓ Uploaded to {remote_path}")
            uploaded += 1
        except subprocess.CalledProcessError as e:
            context.log.error(f"    ✗ Upload failed for {session_name}: {e.stderr}")

    context.log.info(f"Uploaded {uploaded}/{len(session_folders)} sorted sessions")
    return uploaded


# ----------------------------------------------------------------------
# AUDIO TRANSCRIPTION OPS
# ----------------------------------------------------------------------


@asset
def download_video(context, wait_for: bool = True):
    """Download video files from MinIO (preserves date/session folder structure)"""
    if wait_for:
        context.log.info("Proceeding after upload completed")

    video_dir = Path("/opt/dagster/data/input_video")

    if video_dir.exists():
        context.log.info(f"Clearing existing videos from {video_dir}")
        shutil.rmtree(video_dir)

    video_dir.mkdir(exist_ok=True, parents=True)
    remote_video_bucket = f"{MINIO_REMOTE}:tastelab-videos-sorted/"

    context.log.info("Downloading video from MinIO...")
    success = rclone_copy_fast(remote_video_bucket, str(video_dir))

    if success:
        video_count = sum(
            1
            for f in video_dir.rglob("*")
            if f.suffix.lower() in [".mp4", ".mov", ".mkv", ".webm"]
        )
        context.log.info(f"Downloaded {video_count} video files (including subfolders)")
    else:
        context.log.warning("No video files found or download failed")

    return str(video_dir)


@asset
def list_session_videos(context, video_dir: str) -> list:
    """Get first video from each session folder for transcription (all videos share same audio)"""
    video_path = Path(video_dir)
    video_extensions = {".mp4", ".mov", ".mkv", ".webm"}
    excluded_folders = {"cv_analysis", "pipeline_outputs"}

    # Group videos by session folder
    sessions = {}
    for f in video_path.rglob("*"):
        if any(excluded in f.parts for excluded in excluded_folders):
            continue
        if f.suffix.lower() in video_extensions:
            session_folder = f.parent
            if session_folder not in sessions:
                sessions[session_folder] = []
            sessions[session_folder].append(f)

    # Take first video from each session (sorted alphabetically)
    selected_videos = []
    for session_folder, videos in sorted(sessions.items()):
        first_video = sorted(videos)[0]
        selected_videos.append(str(first_video))
        context.log.info(
            f"  {session_folder.name}: selected {first_video.name} (from {len(videos)} videos)"
        )

    context.log.info(
        f"Selected {len(selected_videos)} videos for transcription (1 per session)"
    )
    return selected_videos


@asset
def transcribe_videos(context, video_files: list) -> list:
    config_path = Path("/opt/dagster/data/.tastelab")
    config_path.mkdir(exist_ok=True)

    processor = TranscriptionProcessor(config_path)
    transcriptions = []

    for idx, video_path in enumerate(video_files, 1):
        if processor.is_video_processed(video_path):
            context.log.info(
                f"[{idx}/{len(video_files)}] Skipping {Path(video_path).name} (already transcribed)"
            )
            continue

        try:
            video_file = Path(video_path)
            context.log.info(
                f"[{idx}/{len(video_files)}] Processing: {video_file.name}"
            )

            cmd = [
                "python",
                "/opt/dagster/app/transcribe_and_summarize.py",
                str(video_file),
                "--speakers",
                "6",
            ]

            context.log.info(f"  Running: {' '.join(cmd)}")

            # Real-time logging with Popen
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd="/opt/dagster/app",
                env=env,
            )

            # Stream output in real-time
            for line in process.stdout:
                context.log.info(line.rstrip())

            process.wait()

            if process.returncode != 0:
                context.log.error(
                    f"  Transcription failed with return code {process.returncode}"
                )
                continue

            # Read transcript from transcripts folder
            transcript_dir = Path("/opt/dagster/app/transcripts")
            json_file = transcript_dir / f"{video_file.stem}.json"

            if not json_file.exists():
                context.log.error(f"  Transcript not found: {json_file}")
                continue

            with open(json_file, "r") as f:
                transcript_data = json.load(f)

            segments = transcript_data.get("segments", [])
            context.log.info(f"  Retrieved {len(segments)} segments")

            # Deduplication
            unique_segments = []
            prev_text = None
            for seg in segments:
                text = seg.get("text", "")
                if text == prev_text:
                    continue
                unique_segments.append(seg)
                prev_text = text

            context.log.info(
                f"  Deduplication: {len(segments)} → {len(unique_segments)} segments"
            )

            transcription_text = "\n".join(s["text"] for s in unique_segments)

            # Read summary from summaries folder
            summary_dir = Path("/opt/dagster/app/summaries")
            summary_file = summary_dir / f"{video_file.stem}_summary.json"

            summary_text = None
            if summary_file.exists():
                try:
                    with open(summary_file, "r") as f:
                        summary_data = json.load(f)
                    summary_text = summary_data.get("summary", "")
                    context.log.info(
                        f"  ✓ Retrieved summary ({len(summary_text)} chars)"
                    )
                except Exception as e:
                    context.log.warning(f"  Could not read summary: {e}")
            else:
                context.log.warning(f"  Summary not found: {summary_file}")

            transcriptions.append(
                {
                    "file": video_path,
                    "filename": video_file.name,
                    "stem": video_file.stem,
                    "transcription": transcription_text,
                    "segments": unique_segments,
                    "summary": summary_text,  # Add summary
                    "language": "en",
                    "num_segments": len(unique_segments),
                    "duration": unique_segments[-1]["end"] if unique_segments else 0.0,
                }
            )

            context.log.info(f"  ✓ Transcribed: {len(unique_segments)} sentences")
            processor.mark_video_processed(video_path)

        except Exception as e:
            context.log.error(f"Failed to transcribe {video_path}: {e}")
            context.log.error(traceback.format_exc())
            continue

    return transcriptions


@asset
def save_transcriptions(context, transcriptions: list) -> str:
    """Save raw transcriptions and summaries preserving folder structure"""
    base_output_dir = Path("/opt/dagster/data/transcripts")
    base_input_dir = Path("/opt/dagster/data/input_video")

    # CLEAR previous transcripts to avoid stale files
    if base_output_dir.exists():
        context.log.info(f"Clearing previous transcripts from {base_output_dir}")
        shutil.rmtree(base_output_dir)

    base_output_dir.mkdir(parents=True, exist_ok=True)

    context.log.info(f"Saving {len(transcriptions)} transcriptions")

    for item in transcriptions:
        try:
            src_file = Path(item["file"])

            # Preserve folder structure
            try:
                rel = src_file.relative_to(base_input_dir)
                out_dir = base_output_dir / rel.parent
            except ValueError:
                out_dir = base_output_dir

            out_dir.mkdir(parents=True, exist_ok=True)
            stem = src_file.stem

            # Save transcript JSON
            json_path = out_dir / f"{stem}.json"
            meta = {
                "source": str(src_file),
                "segments": item.get("segments"),
                "language": item.get("language", "en"),
                "num_segments": item.get("num_segments", 0),
                "duration": item.get("duration", 0.0),
                "length_chars": len(item.get("transcription", "")),
            }
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(meta, jf, indent=2, ensure_ascii=False)
            context.log.info(f"  ✓ Saved transcript: {json_path.name}")

            # Save summary JSON if available
            summary = item.get("summary")
            if summary:
                summary_dir = out_dir / "pipeline_outputs" / "summaries"
                summary_dir.mkdir(
                    parents=True, exist_ok=True
                )  # Create the summary folder

                summary_path = summary_dir / f"{stem}.summary.json"
                summary_meta = {
                    "source": str(src_file),
                    "summary": summary,
                    "summary_length": len(summary),
                }
                with open(summary_path, "w", encoding="utf-8") as sf:
                    json.dump(summary_meta, sf, indent=2, ensure_ascii=False)
                context.log.info(f"  ✓ Saved summary: {summary_path.name}")

        except Exception as e:
            context.log.error(f"Failed to save: {e}")
            continue

    context.log.info(f"Saved {len(transcriptions)} transcriptions to {base_output_dir}")
    return str(base_output_dir)


@asset
def upload_transcriptions(context, transcripts_dir: str) -> int:
    """Upload transcriptions and summaries to MinIO session-by-session"""
    transcripts_path = Path(transcripts_dir)
    remote_bucket = f"{MINIO_REMOTE}:tastelab-videos-processed/"
    uploaded = 0

    context.log.info("Uploading transcriptions to MinIO...")

    for date_folder in transcripts_path.iterdir():
        if not date_folder.is_dir():
            continue

        for session_folder in date_folder.iterdir():
            if not session_folder.is_dir():
                continue

            remote_path = f"{remote_bucket}{date_folder.name}/{session_folder.name}/"

            context.log.info(f"  → Uploading {date_folder.name}/{session_folder.name}")

            try:
                # Upload transcript JSON files (root level)
                result = subprocess.run(
                    [
                        "rclone",
                        "copy",
                        str(session_folder),
                        remote_path,
                        "--include",
                        "*.json",
                        "--exclude",
                        "summaries/",  # Exclude summaries folder from this copy
                        "--progress",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                context.log.info(f"    ✓ Uploaded transcripts")

                # Upload summaries subfolder separately
                summaries_folder = session_folder / "pipeline_outputs" / "summaries"
                if summaries_folder.exists():
                    remote_summaries_path = f"{remote_path}pipeline_outputs/summaries/"
                    result = subprocess.run(
                        [
                            "rclone",
                            "copy",
                            str(summaries_folder),
                            remote_summaries_path,
                            "--progress",
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    context.log.info(f"    ✓ Uploaded summaries")

                uploaded += 1
            except subprocess.CalledProcessError as e:
                context.log.error(f"    ✗ Upload failed: {e.stderr}")

    context.log.info(f"Uploaded transcriptions for {uploaded} sessions")
    return uploaded


# ----------------------------------------------------------------------
# NLP OPS
# ----------------------------------------------------------------------


@asset
def nlp_pipeline(context, transcripts_dir):
    """Run NLP pipeline on unprocessed sessions with transcripts."""
    import time

    project_root = Path(__file__).parent
    transcripts_path = Path(transcripts_dir)
    config_path = Path("/opt/dagster/data/.tastelab")
    config_path.mkdir(exist_ok=True)

    # Get optional session filter from config
    only_session = (
        context.op_config.get("only_session", None) if context.op_config else None
    )

    if only_session:
        context.log.info(f"Filtering to only process: {only_session}")

    nlp_processor = NLPProcessor(config_path)
    all_results = []

    # Define shared output directories
    output_dirs_to_clear = [
        project_root / "summaries",
        project_root / "sentiment_analysis",
        project_root / "outputs" / "insights",
        project_root / "outputs" / "analysis",
        project_root / "dashboard_data",
    ]

    # Global transcripts directory that NLP scripts expect
    global_transcripts = project_root / "transcripts"

    date_folders = [d for d in transcripts_path.iterdir() if d.is_dir()]

    # Count total sessions (including already processed)
    total_sessions = sum(
        len([s for s in df.iterdir() if s.is_dir()]) for df in date_folders
    )
    processed_count = 0
    successfully_processed = 0
    overall_start = time.time()

    for date_folder in date_folders:
        session_folders = [d for d in date_folder.iterdir() if d.is_dir()]

        for session_folder in session_folders:
            processed_count += 1

            # Skip if filtering to specific session
            session_path = f"{date_folder.name}/{session_folder.name}"
            if only_session and session_path != only_session:
                context.log.info(f"⊘ Skipping {session_path} (not target session)")
                continue

        if nlp_processor.is_session_processed(session_folder):
            context.log.info(
                f"⊘ [{processed_count}/{total_sessions}] Skipping {session_folder.name} (already processed)"
            )
            continue

        json_files = list(session_folder.glob("*.json"))
        if not json_files:
            context.log.info(
                f"⊘ [{processed_count}/{total_sessions}] Skipping {session_folder.name} (no transcripts found)"
            )
            continue

        context.log.info(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        context.log.info(
            f"📊 [{processed_count}/{total_sessions}] Processing NLP for: {session_folder.name}"
        )
        context.log.info(f"  Found {len(json_files)} transcript(s)")

        session_start = time.time()

        # Process each transcript file individually
        for transcript_idx, json_file in enumerate(json_files, 1):
            context.log.info(
                f"  → Processing transcript {transcript_idx}/{len(json_files)}: {json_file.name}"
            )

            # CLEAR shared output directories before processing each transcript
            context.log.info(f"    Clearing shared output directories...")
            for output_dir in output_dirs_to_clear:
                if output_dir.exists():
                    shutil.rmtree(output_dir)

            # Copy the file BEFORE clearing global_transcripts
            temp_copy = Path(tempfile.mkdtemp()) / json_file.name
            shutil.copy2(json_file, temp_copy)

            # Now clear global transcripts
            if global_transcripts.exists():
                shutil.rmtree(global_transcripts)
            global_transcripts.mkdir(parents=True)

            # Copy from temp location to where run_all.py expects it
            shutil.copy2(temp_copy, global_transcripts / json_file.name)
            context.log.info(
                f"    Copied transcript to {global_transcripts / json_file.name}"
            )

            # Run NLP pipeline for THIS transcript
            cmd = [
                sys.executable,
                str(project_root / "run_all3.py"),  # ← Use parallel version
                "--lang",
                "auto",
            ]

            context.log.info(f"    Command: {' '.join(cmd)}")

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    cwd=str(project_root),
                    timeout=900,  # 15 minute timeout per transcript
                )

                # Log output (last 50 lines of stdout)
                if result.stdout:
                    stdout_lines = result.stdout.splitlines()
                    for line in stdout_lines[-50:]:
                        context.log.info(f"    {line}")

                # Log stderr (last 20 lines)
                if result.stderr:
                    stderr_lines = result.stderr.splitlines()
                    for line in stderr_lines[-20:]:
                        context.log.warning(f"    [stderr] {line}")

                if result.returncode != 0:
                    context.log.error(f"    ✗ NLP failed for {json_file.name}")
                    context.log.error(f"      Exit code: {result.returncode}")
                    continue  # Continue to next transcript

                context.log.info(f"    ✓ NLP completed for {json_file.name}")

                # Move outputs to session's pipeline_outputs folder
                output_dir = session_folder / "pipeline_outputs"
                output_dir.mkdir(parents=True, exist_ok=True)

                # Copy outputs to session folder
                for source_name, source_path in {
                    "summaries": project_root / "summaries",
                    "sentiment_analysis": project_root / "sentiment_analysis",
                    "insights": project_root / "outputs" / "insights",
                    "analysis": project_root / "outputs" / "analysis",
                    "dashboard_data": project_root / "dashboard_data",
                }.items():
                    if source_path.exists():
                        dest_path = output_dir / source_name
                        dest_path.mkdir(parents=True, exist_ok=True)

                        # Copy all files from source to dest
                        for file in source_path.rglob("*"):
                            if file.is_file():
                                rel_path = file.relative_to(source_path)
                                dest_file = dest_path / rel_path
                                dest_file.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(file, dest_file)

                        context.log.info(
                            f"      Copied {source_name}/ to pipeline_outputs/"
                        )

            except subprocess.TimeoutExpired:
                context.log.error(f"    ✗ NLP timed out for {json_file.name} (>15 min)")
                continue

            except Exception as e:
                context.log.error(f"    ✗ NLP failed for {json_file.name}: {e}")
                context.log.error(traceback.format_exc())
                continue

        # Mark session as processed after all transcripts done
        session_duration = time.time() - session_start
        nlp_processor.mark_session_processed(session_folder)
        successfully_processed += 1

        # LOG TIMING
        context.log.info(
            f"✓ NLP completed for {session_folder.name} ({len(json_files)} transcripts)"
        )
        context.log.info(
            f"  ⏱️  Duration: {session_duration:.1f}s ({session_duration/60:.1f} min)"
        )

        # Calculate ETA
        if successfully_processed > 0:
            elapsed_total = time.time() - overall_start
            avg_per_session = elapsed_total / successfully_processed
            remaining = total_sessions - processed_count
            eta_seconds = avg_per_session * remaining
            context.log.info(
                f"  📈 Progress: {processed_count}/{total_sessions} sessions checked"
            )
            context.log.info(f"  ⏰ ETA: {eta_seconds/60:.1f} min remaining")

        context.log.info(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

        all_results.append(
            {
                "project_root": str(project_root),
                "session_folder": str(session_folder),
                "date_name": date_folder.name,
                "session_name": session_folder.name,
                "duration_seconds": session_duration,
            }
        )

    total_duration = time.time() - overall_start
    context.log.info(f"\n{'='*50}")
    context.log.info(f"🎉 NLP PIPELINE COMPLETE")
    context.log.info(
        f"  Successfully processed: {len(all_results)}/{total_sessions} sessions"
    )
    context.log.info(
        f"  Total time: {total_duration/60:.1f} min ({total_duration/3600:.1f} hours)"
    )
    if all_results:
        avg_time = sum(r["duration_seconds"] for r in all_results) / len(all_results)
        context.log.info(
            f"  Average per session: {avg_time:.1f}s ({avg_time/60:.1f} min)"
        )
    context.log.info(f"{'='*50}\n")

    return all_results


@asset
def upload_nlp_results(context, nlp_results):
    """Upload NLP outputs for all processed sessions"""
    uploaded = 0

    for nlp_info in nlp_results:
        session_folder = Path(nlp_info["session_folder"])
        date_name = nlp_info["date_name"]
        session_name = nlp_info["session_name"]

        # Upload from session's pipeline_outputs folder (not project root!)
        local_pipeline_outputs = session_folder / "pipeline_outputs"

        if not local_pipeline_outputs.exists():
            context.log.warning(f"⊘ No pipeline_outputs for {session_name}")
            continue

        base_remote_path = f"{MINIO_REMOTE}:tastelab-videos-processed/{date_name}/{session_name}/pipeline_outputs/"

        context.log.info(f"Uploading NLP outputs for {session_name}")
        context.log.info(f"  Source: {local_pipeline_outputs}")
        context.log.info(f"  Target: {base_remote_path}")

        # Upload each subdirectory
        for output_dir in local_pipeline_outputs.iterdir():
            if not output_dir.is_dir():
                continue

            remote_path = f"{base_remote_path}{output_dir.name}/"
            context.log.info(f"  → Uploading {output_dir.name}/")

            try:
                result = subprocess.run(
                    ["rclone", "copy", str(output_dir), remote_path, "--progress"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                context.log.info(f"    ✓ Uploaded {output_dir.name}")
            except subprocess.CalledProcessError as e:
                context.log.error(
                    f"    ✗ Upload failed for {output_dir.name}: {e.stderr}"
                )
                context.log.info(f"  → Copying metadata.json to processed bucket")
        try:
            remote_metadata_src = f"{MINIO_REMOTE}:tastelab-videos-sorted/{date_name}/{session_name}/metadata.json"
            remote_metadata_dest = f"{MINIO_REMOTE}:tastelab-videos-processed/{date_name}/{session_name}/metadata.json"

            result = subprocess.run(
                ["rclone", "copyto", remote_metadata_src, remote_metadata_dest],
                capture_output=True,
                text=True,
                check=True,
            )
            context.log.info(f"    ✓ Uploaded metadata.json")
        except subprocess.CalledProcessError as e:
            context.log.warning(f"    ⚠ Failed to copy metadata.json: {e.stderr}")

        uploaded += 1

    context.log.info(
        f"✓ Uploaded NLP outputs for {uploaded}/{len(nlp_results)} sessions"
    )
    return uploaded


@asset
def wait_for_upload(context, upload_count: int):
    """Wait for upload to complete before downloading"""
    context.log.info(f"Upload completed: {upload_count} sessions uploaded")
    return True


# ----------------------------------------------------------------------
# CV DETECTION OPS
# ----------------------------------------------------------------------


@asset(config_schema={"session": Field(str, is_required=False)})
def run_cv_autolabel(context, wait_for: bool = True):
    """Process all unprocessed sessions from sorted bucket"""
    session_override = context.op_config.get("session")
    if wait_for:
        context.log.info("Proceeding after upload completed")
    config_path = Path("/opt/dagster/data/.tastelab")
    config_path.mkdir(exist_ok=True)

    cv_processor = CVProcessor(config_path)

    # List all date folders in sorted bucket
    result = subprocess.run(
        ["rclone", "lsf", f"{MINIO_REMOTE}:tastelab-videos-sorted/", "--dirs-only"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        context.log.error(f"Failed to list sorted bucket: {result.stderr}")
        return ([], [])

    date_folders = [
        d.strip("/") for d in result.stdout.strip().split("\n") if d.strip()
    ]
    context.log.info(f"Found {len(date_folders)} date folders")

    all_session_folders = []
    all_crop_results = []

    for date_folder in date_folders:
        # List sessions in this date folder
        result = subprocess.run(
            [
                "rclone",
                "lsf",
                f"{MINIO_REMOTE}:tastelab-videos-sorted/{date_folder}/",
                "--dirs-only",
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            context.log.warning(f"Failed to list sessions in {date_folder}")
            continue

        session_names = [
            s.strip("/") for s in result.stdout.strip().split("\n") if s.strip()
        ]

        for session_name in session_names:
            session_path = f"{date_folder}/{session_name}"

            if session_override and session_override != session_path:
                continue
            # Skip if already processed
            if cv_processor.is_session_processed(session_path):
                context.log.info(f"⊘ Skipping {session_path} (already processed)")
                continue

            context.log.info(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            context.log.info(f"Processing: {session_path}")

            # Download videos
            remote_sorted_bucket = (
                f"{MINIO_REMOTE}:tastelab-videos-sorted/{session_path}/"
            )
            local_base = Path(f"/opt/dagster/data/sessions/{session_path}")
            local_base.mkdir(parents=True, exist_ok=True)

            context.log.info(f"Downloading videos from {remote_sorted_bucket}")
            success = rclone_copy_fast(remote_sorted_bucket, str(local_base))

            if not success:
                context.log.error(f"Failed to download videos for {session_path}")
                continue

            videos = [
                f
                for f in local_base.iterdir()
                if f.is_file() and f.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
            ]

            video_paths = sorted([str(v) for v in videos])

            # Save video mapping (camera_X -> original video name)
            video_mapping = {
                f"camera_{i+1}": Path(v).stem for i, v in enumerate(video_paths)
            }
            mapping_dir = Path("/opt/dagster/data/.tastelab/video_mappings")
            mapping_dir.mkdir(parents=True, exist_ok=True)
            mapping_file = mapping_dir / f"{date_folder}_{session_name}.json"
            with open(mapping_file, "w") as f:
                json.dump(video_mapping, f, indent=2)
            context.log.info(f"Saved video mapping to {mapping_file}")

            context.log.info(f"Found {len(video_paths)} video(s)")

            if not video_paths:
                context.log.warning(f"No videos found in {session_path}, skipping")
                continue

            for i, video_path in enumerate(video_paths, 1):
                context.log.info(f"  [{i}/{len(video_paths)}] {Path(video_path).name}")

            output_dir = f"/opt/dagster/data/raw_crops/{session_path}"

            try:
                context.log.info(
                    f"Starting parallel tracking for {len(video_paths)} videos..."
                )
                context.log.info(f"Output: {output_dir}")
                Path(output_dir).mkdir(parents=True, exist_ok=True)

                # Pre-load YOLO model to avoid race conditions
                context.log.info("Pre-loading YOLO model to avoid race conditions...")
                try:
                    test_model = YOLO("yolov8n.pt")
                    del test_model
                    context.log.info("✓ YOLO model cached successfully")
                except Exception as e:
                    context.log.error(f"Failed to pre-load YOLO: {e}")

                # Prepare arguments: (video_path, output_dir, camera_idx, gpu_id)
                args = [
                    (video_path, output_dir, i, 0)  # Alternate between GPU 0 and 1
                    for i, video_path in enumerate(video_paths)
                ]

                # Process videos in parallel
                all_track_ids = []
                successful_videos = 0

                with ProcessPoolExecutor(max_workers=4) as executor:
                    future_to_video = {
                        executor.submit(process_single_video_tracking, arg): arg[0]
                        for arg in args
                    }

                    completed = 0
                    for future in as_completed(future_to_video):
                        video_path_result = future_to_video[future]
                        completed += 1

                        try:
                            result = future.result()

                            if result["success"]:
                                context.log.info(
                                    f"  [{completed}/{len(video_paths)}] ✓ {Path(video_path_result).name}: "
                                    f"{result['num_tracks']} tracks in {result['camera_name']}"
                                )
                                for track_id in result["track_ids"]:
                                    all_track_ids.append(
                                        f"{result['camera_name']}/{track_id}"
                                    )
                                successful_videos += 1
                            else:
                                context.log.error(
                                    f"  [{completed}/{len(video_paths)}] ✗ {Path(video_path_result).name}: "
                                    f"{result['error']}"
                                )

                        except Exception as e:
                            context.log.error(
                                f"  [{completed}/{len(video_paths)}] ✗ {Path(video_path_result).name}: {e}"
                            )

                context.log.info(
                    f"✓ CV detection completed: {successful_videos}/{len(video_paths)} videos, "
                    f"{len(all_track_ids)} total tracks"
                )
                track_ids = all_track_ids

                all_session_folders.append(str(local_base))
                all_crop_results.append(
                    {
                        "session_path": session_path,
                        "date_folder": date_folder,
                        "session_name": session_name,
                        "track_ids": track_ids,
                        "output_dir": output_dir,
                    }
                )

                # Mark as processed
                cv_processor.mark_session_processed(session_path)
                context.log.info(f"✓ Marked {session_path} as processed")

            except Exception as e:
                context.log.error(f"CV detection failed for {session_path}: {e}")
                context.log.error(traceback.format_exc())
                continue

            context.log.info(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    context.log.info(f"\n{'='*50}")
    context.log.info(f"CV AUTOLABEL COMPLETE")
    context.log.info(f"  Processed: {len(all_crop_results)} sessions")
    context.log.info(f"{'='*50}\n")

    return all_session_folders, all_crop_results


@asset
def create_labeling_job(context, run_cv_autolabel_result):
    session_folders, crop_results = run_cv_autolabel_result
    MAX_TRACKS_PER_CAMERA = 3
    MIN_IMAGES_PER_TRACK = 5

    for crop_result in crop_results:
        job_id = str(uuid.uuid4())[:8]
        date_folder = crop_result["date_folder"]
        session_name = crop_result["session_name"]
        track_ids = crop_result["track_ids"]
        output_dir = crop_result["output_dir"]

        context.log.info(
            f"Creating labeling job {job_id} for {date_folder}/{session_name}"
        )
        context.log.info(f"  Total tracks found: {len(track_ids)}")
        context.log.info(f"  Uploading all crops for future inference...")
        remote_all_crops = f"{MINIO_REMOTE}:all-crops/{date_folder}/{session_name}/"
        rclone_copy_fast(output_dir, remote_all_crops)
        context.log.info(f"  ✓ Uploaded all crops to {remote_all_crops}")
        camera_tracks = {}

        for track_id in track_ids:
            camera, track = track_id.split("/")
            track_path = Path(f"{output_dir}/{camera}/{track}")
            image_count = len(list(track_path.glob("*.jpg")))

            if image_count >= MIN_IMAGES_PER_TRACK:
                if camera not in camera_tracks:
                    camera_tracks[camera] = []
                camera_tracks[camera].append(
                    {"track_id": track_id, "image_count": image_count}
                )

        # Take top N from each camera
        groups = []
        for camera, tracks in camera_tracks.items():
            sorted_tracks = sorted(tracks, key=lambda x: x["image_count"], reverse=True)
            selected = sorted_tracks[:MAX_TRACKS_PER_CAMERA]

            context.log.info(
                f"  {camera}: {len(selected)}/{len(tracks)} tracks selected"
            )

            for t in selected:
                track_id = t["track_id"]
                camera, track = track_id.split("/")
                groups.append(
                    {
                        "group_id": f"{camera}_{track}",
                        "camera": camera,
                        "track": track,
                        "image_count": t["image_count"],
                    }
                )

        context.log.info(
            f"  Selected {len(groups)} tracks for labeling (from {len(track_ids)} total)"
        )

        if not groups:
            context.log.warning(f"  No tracks met criteria, skipping job creation")
            continue

        # Status.json format that Flask expects
        status_data = {
            "job_id": job_id,
            "experiment_name": f"{date_folder}/{session_name}",
            "status": "pending",
            "created_at": datetime.now().isoformat(),
            "groups": groups,
            "labeled_groups": [],
            "participant_count": 6,
            "assignments": {},
        }

        # Write status.json locally
        local_status_path = f"/tmp/{job_id}_status.json"
        with open(local_status_path, "w") as f:
            json.dump(status_data, f)

        # Upload to labeling-jobs/{job_id}/status.json
        remote_jobs_path = f"{MINIO_REMOTE}:labeling-jobs/{job_id}/"

        final_status_path = "/tmp/status.json"
        os.rename(local_status_path, final_status_path)
        rclone_copy_fast(final_status_path, remote_jobs_path)
        os.remove(final_status_path)

        context.log.info(f"  Uploaded status.json to {remote_jobs_path}")

        # Upload raw crops only for selected groups
        for group in groups:
            camera = group["camera"]
            track = group["track"]
            group_id = group["group_id"]

            local_crop_path = f"{output_dir}/{camera}/{track}/"
            remote_crop_path = f"{MINIO_REMOTE}:raw-crops/{job_id}/{group_id}/"

            rclone_copy_fast(local_crop_path, remote_crop_path)

        context.log.info(f"✓ Job {job_id} ready for labeling at /manual-annotation")
        context.log.info(f"  - {len(groups)} groups to label")
        context.log.info(
            f"  - Remaining {len(track_ids) - len(groups)} tracks for inference"
        )


@asset
def cv_training_op(context, job_info: dict):
    from pathlib import Path

    job_id = job_info.get("job_id")
    session_path = job_info.get("session_path", "")

    context.log.info(f"Starting CV training for job {job_id}")
    context.log.info(f"  Session: {session_path}")

    local_labeled_dir = Path(f"/opt/dagster/data/labeled/{session_path}")
    local_labeled_dir.mkdir(parents=True, exist_ok=True)

    remote_labeled = f"{MINIO_REMOTE}:labeled-data/{session_path}/"

    context.log.info(f"Downloading labeled data from {remote_labeled}")
    success = rclone_copy_fast(remote_labeled, str(local_labeled_dir))

    if not success:
        context.log.error("Failed to download labeled data")
        return None

    # Check what was downloaded
    person_folders = [
        d for d in local_labeled_dir.iterdir() if d.is_dir() and d.name.isdigit()
    ]
    context.log.info(
        f"Found {len(person_folders)} person classes: {[d.name for d in person_folders]}"
    )

    if len(person_folders) < 2:
        context.log.error(
            "Need at least 2 person classes to train. Complete more labeling first."
        )
        return None

    # Count images per class
    for person_dir in person_folders:
        image_count = len(list(person_dir.glob("*.jpg")))
        context.log.info(f"  Person {person_dir.name}: {image_count} images")

    # Define output paths with job_id in filename
    model_dir = local_labeled_dir.parent / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_save_path = str(model_dir / f"{job_id}_reid_model.pth")
    class_map_path = str(model_dir / f"{job_id}.class_mapping.json")

    try:
        context.log.info("Starting model training...")
        context.log.info(f"  Dataset root: {local_labeled_dir}")
        context.log.info(f"  Model output: {model_save_path}")

        result = run_training(
            DATASET_ROOT=str(local_labeled_dir),
            SUBFOLDERS=["."],
            model_save_path=model_save_path,
            class_map_path=class_map_path,
            logger=context.log.info,
        )

        context.log.info(
            f"✓ Model trained with {result['best_val_acc']:.2f}% validation accuracy"
        )

        # Upload model to MinIO
        remote_model_path = f"{MINIO_REMOTE}:labeled-data/{session_path}/model/"
        rclone_copy_fast(str(model_dir), remote_model_path)
        context.log.info(f"✓ Model uploaded to {remote_model_path}")

        return {
            "job_id": job_id,
            "session_path": session_path,
            "model_path": f"labeled-data/{session_path}/model/{job_id}_reid_model.pth",
            "num_classes": result["num_classes"],
            "best_val_acc": result["best_val_acc"],
        }

    except Exception as e:
        context.log.error(f"✗ CV training failed: {e}")
        context.log.error(traceback.format_exc())
        return None


@asset
def cv_inference_op(context, training_result: dict):
    """Run inference on remaining unlabeled crops and aggregate into visits"""

    if training_result is None:
        context.log.error("No training result provided")
        return None

    job_id = training_result.get("job_id")
    session_path = training_result.get("session_path")  # "2025-12-09/Test_Session_1530"

    context.log.info(f"Starting inference for job {job_id}")
    context.log.info(f"  Session: {session_path}")

    # Download model from MinIO
    local_model_dir = Path(f"/opt/dagster/data/models/{session_path}")
    local_model_dir.mkdir(parents=True, exist_ok=True)

    remote_model_path = f"{MINIO_REMOTE}:labeled-data/{session_path}/model/"
    context.log.info(f"Downloading model from {remote_model_path}")
    rclone_copy_fast(remote_model_path, str(local_model_dir))

    # Local paths for model files
    model_path = str(local_model_dir / f"{job_id}_reid_model.pth")
    class_mapping_path = str(local_model_dir / f"{job_id}.class_mapping.json")

    # Download ALL crops
    local_all_crops = Path(f"/opt/dagster/data/all_crops/{session_path}")
    local_all_crops.mkdir(parents=True, exist_ok=True)

    remote_all_crops = f"{MINIO_REMOTE}:all-crops/{session_path}/"
    context.log.info(f"Downloading all crops from {remote_all_crops}")
    rclone_copy_fast(remote_all_crops, str(local_all_crops))

    # Download labeled crops (to exclude them)
    local_labeled = Path(f"/opt/dagster/data/labeled/{session_path}")
    local_labeled.mkdir(parents=True, exist_ok=True)

    remote_labeled = f"{MINIO_REMOTE}:labeled-data/{session_path}/labeled/"
    rclone_copy_fast(remote_labeled, str(local_labeled))

    # Get all image paths
    all_images = set(str(p) for p in local_all_crops.rglob("*.jpg"))

    # Get labeled image filenames (to exclude)
    labeled_filenames = set()
    for p in local_labeled.rglob("*.jpg"):
        labeled_filenames.add(p.name)

    context.log.info(f"Total crops: {len(all_images)}")
    context.log.info(f"Labeled crops: {len(labeled_filenames)}")

    # Filter out labeled images
    inference_images = []
    for img_path in all_images:
        filename = Path(img_path).name
        is_labeled = any(filename in lf for lf in labeled_filenames)
        if not is_labeled:
            inference_images.append(img_path)

    context.log.info(f"Images for inference: {len(inference_images)}")

    if not inference_images:
        context.log.warning("No unlabeled images found for inference")
        return None

    # Run inference
    raw_results = run_inference(
        image_paths=inference_images,
        model_path=model_path,
        class_mapping_path=class_mapping_path,
        logger=context.log.info,
        batch_size=100,  # ADD THIS LINE
        max_workers=4,  # ADD THIS LINE
        num_gpus=2,  # ADD THIS LINE
    )

    # Get video metadata for timestamp
    remote_metadata = (
        f"{MINIO_REMOTE}:tastelab-videos-sorted/{session_path}/metadata.json"
    )
    local_metadata = local_model_dir / "metadata.json"

    context.log.info(f"Downloading metadata from {remote_metadata}")
    # Get the first video name (same as transcription uses)

    # Download metadata
    try:
        result = subprocess.run(
            ["rclone", "copyto", remote_metadata, str(local_metadata)],
            capture_output=True,
            text=True,
            check=True,
        )
        context.log.info(f"✓ Downloaded metadata.json")
    except subprocess.CalledProcessError as e:
        context.log.warning(f"Failed to download metadata: {e.stderr}")

    if local_metadata.exists():
        with open(local_metadata, "r") as f:
            metadata = json.load(f)
        video_start_time = metadata.get("timestamp", datetime.now().isoformat())
        fps = 30
    else:
        context.log.warning(f"Metadata not found, using defaults")
        video_start_time = datetime.now().isoformat()
        fps = 30
        metadata = {}

    # Get the first video name (same as transcription uses)
    videos = metadata.get("videos", [])
    if videos:
        # Sort by new_filename to match transcription's alphabetical selection
        sorted_videos = sorted(videos, key=lambda v: v.get("new_filename", ""))
        first_video_name = Path(sorted_videos[0].get("new_filename", "")).stem
    else:
        first_video_name = "unknown"

    context.log.info(f"Using video name: {first_video_name}")

    # Aggregate into visits
    aggregated_results = aggregate_inference_results(
        inference_results=raw_results,
        video_start_time=video_start_time,
        fps=fps,
        gap_seconds=1.0,
        logger=context.log.info,
    )

    # Save results locally
    local_output_dir = Path(f"/opt/dagster/data/cv_results/{session_path}")
    if local_output_dir.exists():
        shutil.rmtree(local_output_dir)
    local_output_dir.mkdir(parents=True, exist_ok=True)

    # Save raw inference results
    raw_file = local_output_dir / f"{first_video_name}.inference_raw.json"
    with open(raw_file, "w") as f:
        json.dump(raw_results, f, indent=2)
    context.log.info(f"Saved inference_raw.json ({len(raw_results)} detections)")

    # Save aggregated detections
    detections_file = local_output_dir / f"{first_video_name}.detections.json"
    with open(detections_file, "w") as f:
        json.dump(aggregated_results, f, indent=2)
    context.log.info(
        f"Saved detections.json ({len(aggregated_results.get('people', []))} people)"
    )

    # Copy model files
    shutil.copy(model_path, local_output_dir / f"{job_id}_reid_model.pth")
    shutil.copy(class_mapping_path, local_output_dir / f"{job_id}.class_mapping.json")

    # Upload to MinIO
    remote_cv_path = f"{MINIO_REMOTE}:tastelab-videos-processed/{session_path}/pipeline_outputs/cv_analysis/"
    rclone_copy_fast(str(local_output_dir), remote_cv_path)
    context.log.info(f"✓ Uploaded to {remote_cv_path}")

    return {
        "job_id": job_id,
        "session_path": session_path,
        "total_images": len(all_images),
        "labeled_images": len(labeled_filenames),
        "inference_images": len(inference_images),
        "people_count": len(aggregated_results.get("people", [])),
        "output_path": f"tastelab-videos-processed/{session_path}/pipeline_outputs/cv_analysis/",
    }


# ----------------------------------------------------------------------
# JOB DEFINITIONS
# ----------------------------------------------------------------------


@job
def preprocessing_job():
    downloaded = download_raw_videos()
    processed = group_and_process_sessions(downloaded)
    validation_result = validate_sessions(processed)
    upload_sorted_videos(validation_result)


@job
def cv_autolabel_job():
    """Extract crops and create labeling jobs"""
    result = run_cv_autolabel()
    create_labeling_job(result)


@job
def cv_training_job():
    """Train person re-identification classifier and run inference"""
    training_result = cv_training_op()
    cv_inference_op(training_result)


@job
def transcription_job():
    # Step 1: Preprocess and validate videos
    downloaded = download_raw_videos()
    processed = group_and_process_sessions(downloaded)
    validated = validate_sessions(processed)
    upload_count = upload_sorted_videos(validated)

    # Step 1.5: Wait for upload to complete
    ready = wait_for_upload(upload_count)

    # Step 2: Download sorted videos AFTER upload completes
    video_dir = download_video(ready)
    video_files = list_session_videos(video_dir)

    # Step 3: Transcribe
    transcriptions = transcribe_videos(video_files)

    # Step 4: Save transcriptions
    transcripts_dir = save_transcriptions(transcriptions)
    upload_transcriptions(transcripts_dir)

    # Step 5: Run NLP pipeline
    nlp_results = nlp_pipeline(transcripts_dir)
    upload_nlp_results(nlp_results)


@job
def full_pipeline_job():
    # Step 1: Preprocess and validate videos
    downloaded = download_raw_videos()
    processed = group_and_process_sessions(downloaded)
    validated = validate_sessions(processed)
    upload_count = upload_sorted_videos(validated)

    # Step 1.5: Wait for upload to complete
    ready = wait_for_upload(upload_count)

    # Step 2: Download sorted videos AFTER upload completes
    video_dir = download_video(ready)
    video_files = list_session_videos(video_dir)

    # Step 3: Transcribe
    transcriptions = transcribe_videos(video_files)

    # Step 4: Save transcriptions
    transcripts_dir = save_transcriptions(transcriptions)
    upload_transcriptions(transcripts_dir)

    # Step 5: Run NLP pipeline
    nlp_results = nlp_pipeline(transcripts_dir)
    upload_nlp_results(nlp_results)

    # Step 6: CV Autolabeling - waits for sorted upload
    result = run_cv_autolabel(ready)
    create_labeling_job(result)


@job
def full_cv_job():
    # Step 1: Preprocess and validate videos
    downloaded = download_raw_videos()
    processed = group_and_process_sessions(downloaded)
    validated = validate_sessions(processed)
    upload_count = upload_sorted_videos(validated)

    # Step 1.5: Wait for upload to complete
    ready = wait_for_upload(upload_count)

    # Step 6: CV Autolabeling - waits for sorted upload
    result = run_cv_autolabel(ready)
    create_labeling_job(result)


# ----------------------------------------------------------------------
# SCHEDULES
# ----------------------------------------------------------------------


@schedule(
    cron_schedule="0 20 * * *",  # every day at 8 PM
    job=full_pipeline_job,
    execution_timezone="Europe/Amsterdam",
)
def daily_pipeline_schedule(context):
    """Run video pipeline daily at 8 PM"""
    return {}


@sensor(
    job=cv_training_job,
    default_status=DefaultSensorStatus.STOPPED,
    minimum_interval_seconds=30,
)
def labeling_complete_sensor(context):
    try:
        response = requests.get(f"{FLASK_URL}/api/annotation/jobs", timeout=10)

        if response.status_code != 200:
            context.log.warning(f"Flask API returned {response.status_code}")
            return SkipReason("Flask API not available")

        jobs = response.json()
        completed_jobs = [j for j in jobs if j.get("status") == "completed"]

        if not completed_jobs:
            return SkipReason("No completed labeling jobs")

        cursor = context.cursor or ""
        processed_job_ids = set(cursor.split(",")) if cursor else set()

        run_requests = []
        new_processed = []

        for job in completed_jobs:
            job_id = job.get("job_id")

            if job_id and job_id not in processed_job_ids:
                context.log.info(f"Found completed job: {job_id}")

                run_requests.append(
                    RunRequest(
                        run_key=f"train_{job_id}",
                        run_config={
                            "ops": {
                                "cv_training_op": {
                                    "inputs": {
                                        "job_info": {
                                            "job_id": job_id,
                                            "session_path": job.get(
                                                "experiment_name", ""
                                            ),  # Fixed
                                        }
                                    }
                                }
                            }
                        },
                    )
                )
                new_processed.append(job_id)

        if run_requests:
            all_processed = processed_job_ids | set(new_processed)
            context.update_cursor(",".join(all_processed))
            return run_requests

        return SkipReason("All completed jobs already processed")

    except requests.RequestException as e:
        context.log.warning(f"Failed to connect to Flask: {e}")
        return SkipReason(f"Flask connection error: {e}")


# ----------------------------------------------------------------------
# DAGSTER DEFINITIONS
# ----------------------------------------------------------------------

defs = Definitions(
    jobs=[
        preprocessing_job,
        transcription_job,
        full_pipeline_job,
        cv_autolabel_job,
        cv_training_job,
        full_cv_job,
    ],
    schedules=[daily_pipeline_schedule],
    sensors=[labeling_complete_sensor],
)
