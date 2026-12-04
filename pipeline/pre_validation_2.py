import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

# Dagster imports
from dagster import AssetExecutionContext, Config, Failure, MetadataValue, Output, asset

# -----------------------------------------------------------------------------
# Configuration Constants
# -----------------------------------------------------------------------------

MIN_VIDEO_SIZE_MB = 30
MIN_VIDEOS_REQUIRED = 3
EXPECTED_VIDEOS = 4
EXPECTED_CODECS = {"h264", "hevc", "h265"}
EXPECTED_FPS = 25
FPS_TOLERANCE = 5
MIN_OVERALL_SCORE = 60


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------


def _parse_frame_rate(r_frame_rate: str) -> float:
    """Parses ffprobe frame rate string."""
    try:
        if "/" in r_frame_rate:
            num, den = r_frame_rate.split("/")
            return float(num) / float(den)
        return float(r_frame_rate)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _get_file_size_mb(file_path: Path) -> float:
    """Returns file size in Megabytes."""
    return file_path.stat().st_size / (1024 * 1024)


# -----------------------------------------------------------------------------
# Validation Checks
# -----------------------------------------------------------------------------


def validate_video_files(session_path: Path) -> Dict[str, Any]:
    issues = []
    video_files = list(session_path.glob("*.mp4"))
    metadata_path = session_path / "metadata.json"
    metadata_exists = metadata_path.exists()

    valid_videos_count = 0

    for vid in video_files:
        size_mb = _get_file_size_mb(vid)
        if size_mb < MIN_VIDEO_SIZE_MB:
            issues.append(
                f"File {vid.name} is too small ({size_mb:.2f} MB < {MIN_VIDEO_SIZE_MB} MB)"
            )
        else:
            valid_videos_count += 1

    if not metadata_exists:
        issues.append("metadata.json is missing")

    score = 0.0
    status = "FAIL"

    if len(video_files) == 0:
        status = "FAIL"
        score = 0.0
        issues.append("No .mp4 files found")
    else:
        if valid_videos_count >= MIN_VIDEOS_REQUIRED and metadata_exists:
            raw_score = (valid_videos_count / EXPECTED_VIDEOS) * 100
            score = min(raw_score, 100.0)

            if valid_videos_count >= EXPECTED_VIDEOS:
                status = "PASS"
            elif valid_videos_count >= MIN_VIDEOS_REQUIRED:
                status = "WARNING"
                issues.append(
                    f"Video count ({valid_videos_count}) below expected ({EXPECTED_VIDEOS})"
                )
        else:
            status = "FAIL"
            score = 0.0
            if valid_videos_count < MIN_VIDEOS_REQUIRED:
                issues.append(f"Valid video count ({valid_videos_count}) below minimum")

    return {
        "check_name": "video_files",
        "status": status,
        "score": round(score, 2),
        "videos_found": len(video_files),
        "valid_videos": valid_videos_count,
        "metadata_valid": metadata_exists,
        "issues": issues,
    }


def validate_video_formats(session_path: Path) -> Dict[str, Any]:
    if not shutil.which("ffprobe"):
        return {
            "check_name": "video_formats",
            "status": "SKIP",
            "score": 100.0,
            "issues": ["ffprobe not installed"],
            "details": [],
        }

    video_files = list(session_path.glob("*.mp4"))
    videos_to_check = video_files[:3]

    details = []
    issues = []
    valid_count = 0

    if not videos_to_check:
        return {
            "check_name": "video_formats",
            "status": "SKIP",
            "score": 0.0,
            "issues": ["No videos to check format"],
            "details": [],
        }

    for vid in videos_to_check:
        try:
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,r_frame_rate",
                "-of",
                "json",
                str(vid),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)

            if not data.get("streams"):
                issues.append(f"{vid.name}: No video stream found")
                continue

            stream = data["streams"][0]
            codec = stream.get("codec_name", "unknown")
            width = stream.get("width", 0)
            height = stream.get("height", 0)
            fps = _parse_frame_rate(stream.get("r_frame_rate", "0/0"))

            is_codec_valid = codec in EXPECTED_CODECS
            is_fps_valid = abs(fps - EXPECTED_FPS) <= FPS_TOLERANCE
            is_valid = is_codec_valid and is_fps_valid

            if is_valid:
                valid_count += 1
            else:
                if not is_codec_valid:
                    issues.append(f"{vid.name}: Invalid codec '{codec}'")
                if not is_fps_valid:
                    issues.append(f"{vid.name}: Invalid FPS {fps:.2f}")

            details.append(
                {
                    "filename": vid.name,
                    "codec": codec,
                    "fps": fps,
                    "resolution": f"{width}x{height}",
                    "valid": is_valid,
                }
            )

        except Exception as e:
            issues.append(f"Error checking {vid.name}: {str(e)}")

    score = (valid_count / len(videos_to_check)) * 100 if videos_to_check else 0.0
    status = "PASS" if score == 100.0 else ("WARNING" if score > 0 else "FAIL")

    return {
        "check_name": "video_formats",
        "status": status,
        "score": round(score, 2),
        "issues": issues,
        "details": details,
    }


def validate_temporal_alignment(session_path: Path) -> Dict[str, Any]:
    metadata_path = session_path / "metadata.json"

    if not metadata_path.exists():
        return {
            "check_name": "temporal_alignment",
            "status": "FAIL",
            "score": 0.0,
            "message": "metadata.json missing",
        }

    try:
        with open(metadata_path, "r") as f:
            meta = json.load(f)

        timestamp = meta.get("timestamp")
        video_count = meta.get("video_count", 0)

        if not timestamp:
            return {
                "check_name": "temporal_alignment",
                "status": "WARNING",
                "score": 50.0,
                "message": "Timestamp missing in metadata",
            }

        status = "PASS" if video_count >= MIN_VIDEOS_REQUIRED else "WARNING"
        score = 100.0 if status == "PASS" else 50.0

        return {
            "check_name": "temporal_alignment",
            "status": status,
            "score": score,
            "message": "Valid" if status == "PASS" else "Video count low",
            "session_timestamp": timestamp,
        }

    except json.JSONDecodeError:
        return {
            "check_name": "temporal_alignment",
            "status": "FAIL",
            "score": 0.0,
            "message": "metadata.json corrupted",
        }


# -----------------------------------------------------------------------------
# Dagster Asset & Orchestration
# -----------------------------------------------------------------------------


class ValidationConfig(Config):
    session_path: str


@asset
def validate_session(
    context: AssetExecutionContext, config: ValidationConfig
) -> Output[float]:
    """
    Validates the raw video session data quality.
    """
    path_obj = Path(config.session_path)

    if not path_obj.exists():
        raise Failure(f"Session path {config.session_path} does not exist.")

    context.log.info(f"=== Starting Validation for Session: {path_obj.name} ===")

    # 1. Run all checks
    checks = [
        validate_video_files(path_obj),
        validate_video_formats(path_obj),
        validate_temporal_alignment(path_obj),
    ]

    # 2. Calculate scores
    valid_scores = [c["score"] for c in checks if c["status"] != "SKIP"]
    overall_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
    overall_score = round(overall_score, 2)

    # 3. Determine proceed flag
    has_failure = any(c["status"] == "FAIL" for c in checks)
    proceed = (not has_failure) and (overall_score >= MIN_OVERALL_SCORE)

    report = {
        "session_path": str(path_obj.absolute()),
        "timestamp": datetime.now().isoformat(),
        "stage": "PRE_PROCESSING",
        "overall_score": overall_score,
        "proceed_to_processing": proceed,
        "checks": checks,
    }

    # 4. Save report to disk (Side Effect)
    report_path = path_obj / f"pre_validation_report_{path_obj.name}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    context.log.info(f"Report saved to {report_path}")

    # 5. Return Output or Raise Failure
    if proceed:
        return Output(
            value=overall_score,
            metadata={
                "status": "PASSED",
                "score": overall_score,
                "report_path": MetadataValue.path(str(report_path)),
                "preview": MetadataValue.json(report),
            },
        )
    else:
        # Dagster Failure ensures the pipeline stops here
        raise Failure(
            description=f"Validation Failed. Score: {overall_score}",
            metadata={
                "status": "FAILED",
                "score": overall_score,
                "issues": MetadataValue.json(
                    [c.get("issues") for c in checks if c.get("issues")]
                ),
            },
        )


def run_validation(session_path: Path, context=None) -> Dict[str, Any]:
    """
    Run validation checks and return results dictionary.
    This is the non-asset version for use in other ops.
    """
    if not session_path.exists():
        return {
            "error": f"Session path {session_path} does not exist",
            "proceed": False,
            "overall_score": 0.0,
        }

    # Run all checks
    checks = [
        validate_video_files(session_path),
        validate_video_formats(session_path),
        validate_temporal_alignment(session_path),
    ]

    # Calculate scores
    valid_scores = [c["score"] for c in checks if c["status"] != "SKIP"]
    overall_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
    overall_score = round(overall_score, 2)

    # Determine proceed flag
    has_failure = any(c["status"] == "FAIL" for c in checks)
    proceed = (not has_failure) and (overall_score >= MIN_OVERALL_SCORE)

    report = {
        "session_path": str(session_path.absolute()),
        "timestamp": datetime.now().isoformat(),
        "stage": "PRE_PROCESSING",
        "overall_score": overall_score,
        "proceed_to_processing": proceed,
        "checks": checks,
    }

    # Save report to disk
    report_path = session_path / "pre_validation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    if context:
        context.log.info(f"Report saved to {report_path}")

    return report
