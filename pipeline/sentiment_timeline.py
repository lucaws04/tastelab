#!/usr/bin/env python3
# sentiment_timeline.py
#
# Generate sentiment timeline visualization data
# - Time-based emotion distribution
# - Emotion transitions
# - Sentiment trends over time
# - Export for visualization libraries
#
# Outputs: writes JSON to ./outputs/

import argparse
import json
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

warnings.filterwarnings("ignore", category=UserWarning)

SENTIMENT_DIR = Path("/opt/dagster/app/sentiment_analysis")
OUTPUTS_DIR = Path("/opt/dagster/app/outputs/analysis")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def find_latest(path: Path, pattern: str) -> Path | None:
    """Find latest file matching pattern"""
    try:
        if not path.exists():
            return None
        files = list(path.rglob(pattern))
        if not files:
            return None
        return max(files, key=lambda p: p.stat().st_mtime)
    except (OSError, ValueError):
        return None


def format_time(seconds: float) -> str:
    """Format time as HH:MM:SS"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def generate_timeline_data(
    sentiment_data: Dict[str, Any], bin_size_seconds: int = 60
) -> Dict[str, Any]:
    """Generate timeline data with time bins"""
    summary = sentiment_data.get("summary", {})
    timeline = summary.get("timeline", [])
    detailed = sentiment_data.get("detailed_analyses", [])

    if not timeline:
        return {}

    # Create time bins
    max_time = max(item.get("time", 0) for item in timeline) if timeline else 0
    rglobal_emotions = set(summary.get("emotion_counts", {}).keys())
    bins = defaultdict(
        lambda: {
            "emotions": Counter(),
            "segments": [],
            "total_segments": 0,
            "total_weight": 0.0,
        }
    )

    # Bin timeline items
    for item in timeline:
        time_val = item.get("time", 0)
        bin_index = int(time_val // bin_size_seconds)
        vector = item.get("vector") or {}
        if vector:
            for emotion, weight in vector.items():
                bins[bin_index]["emotions"][emotion] += weight
                rglobal_emotions.add(emotion)
            bins[bin_index]["total_weight"] += sum(vector.values()) or 1.0
        else:
            emotion = item.get("emotion", "neutral")
            rglobal_emotions.add(emotion)
            bins[bin_index]["emotions"][emotion] += 1.0
            bins[bin_index]["total_weight"] += 1.0
        bins[bin_index]["segments"].append(item)
        bins[bin_index]["total_segments"] += 1

    # Convert to list format
    timeline_bins = []
    for bin_idx in sorted(bins.keys()):
        bin_data = bins[bin_idx]
        start_time = bin_idx * bin_size_seconds
        end_time = (bin_idx + 1) * bin_size_seconds
        emotion_counts = {
            emotion: round(bin_data["emotions"].get(emotion, 0.0), 3)
            for emotion in sorted(rglobal_emotions)
        }
        total_weight = bin_data["total_weight"] or 1.0

        timeline_bins.append(
            {
                "bin_index": bin_idx,
                "start_time": start_time,
                "end_time": end_time,
                "start_time_formatted": format_time(start_time),
                "end_time_formatted": format_time(end_time),
                "emotion_counts": emotion_counts,
                "emotion_percentages": {
                    e: (c / total_weight * 100) if total_weight > 0 else 0
                    for e, c in emotion_counts.items()
                },
                "dominant_emotion": max(emotion_counts.items(), key=lambda x: x[1])[0]
                if emotion_counts
                else "neutral",
                "total_segments": bin_data["total_segments"],
                "total_weight": round(total_weight, 3),
            }
        )

    # Calculate transitions
    transitions = []
    for i in range(len(timeline_bins) - 1):
        current = timeline_bins[i]
        next_bin = timeline_bins[i + 1]

        current_emotion = current["dominant_emotion"]
        next_emotion = next_bin["dominant_emotion"]

        if current_emotion != next_emotion:
            transitions.append(
                {
                    "from_time": current["start_time"],
                    "to_time": next_bin["start_time"],
                    "from_emotion": current_emotion,
                    "to_emotion": next_emotion,
                    "transition_type": f"{current_emotion} → {next_emotion}",
                }
            )

    return {
        "timeline_bins": timeline_bins,
        "transitions": transitions,
        "bin_size_seconds": bin_size_seconds,
        "total_bins": len(timeline_bins),
        "total_transitions": len(transitions),
        "emotions": sorted(rglobal_emotions),
    }


def generate_chart_data(sentiment_data: Dict[str, Any]) -> Dict[str, Any]:
    """Generate data ready for charting libraries"""
    summary = sentiment_data.get("summary", {})
    timeline = summary.get("timeline", [])

    if not timeline:
        return {}

    # Emotion series for line/area charts
    emotion_series = defaultdict(list)
    time_points = []

    for item in timeline:
        time_val = item.get("time", 0)
        emotion = item.get("emotion", "neutral")
        confidence = item.get("confidence", 0.5)

        time_points.append(time_val)
        emotion_series[emotion].append({"time": time_val, "confidence": confidence})

    # Convert to chart format
    chart_series = []
    for emotion, data_points in emotion_series.items():
        chart_series.append(
            {
                "name": emotion,
                "data": [
                    {"x": point["time"], "y": point["confidence"]}
                    for point in data_points
                ],
            }
        )

    # Pie chart data
    emotion_counts = summary.get("emotion_counts", {})
    pie_data = [
        {"name": emotion, "value": count} for emotion, count in emotion_counts.items()
    ]

    return {
        "line_chart": {
            "series": chart_series,
            "x_axis_label": "Time (seconds)",
            "y_axis_label": "Confidence",
        },
        "pie_chart": {"data": pie_data},
        "bar_chart": {
            "categories": list(emotion_counts.keys()),
            "values": list(emotion_counts.values()),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate sentiment timeline visualization data"
    )
    parser.add_argument("--sentiment", help="Specific sentiment JSON file")
    parser.add_argument(
        "--bin-size",
        type=int,
        default=60,
        help="Time bin size in seconds (default: 60)",
    )
    parser.add_argument(
        "--format", choices=["json", "chart"], default="json", help="Output format"
    )
    args = parser.parse_args()

    try:
        if not SENTIMENT_DIR.exists():
            raise FileNotFoundError(f"Missing folder: {SENTIMENT_DIR.resolve()}")

        # Load sentiment data - try multiple times if file not found (might still be writing)
        sent_path = None
        max_retries = 3
        retry_delay = 1.0

        for attempt in range(max_retries):
            if args.sentiment:
                sent_path = Path(args.sentiment)
                if not sent_path.is_absolute():
                    sent_path = SENTIMENT_DIR / sent_path
            else:
                sent_path = find_latest(SENTIMENT_DIR, "*.sentiment.json")

            if sent_path and sent_path.exists():
                break

            if attempt < max_retries - 1:
                print(
                    f"[wait] Sentiment file not found, retrying in {retry_delay}s... (attempt {attempt + 1}/{max_retries})"
                )
                time.sleep(retry_delay)
            else:
                # Last attempt - check if directory exists and list files
                if SENTIMENT_DIR.exists():
                    all_files = list(SENTIMENT_DIR.rglob("*.sentiment.json"))
                    if all_files:
                        print(
                            f"[info] Found {len(all_files)} sentiment file(s), but none match latest pattern"
                        )
                        print(
                            f"[info] Available files: {[f.name for f in all_files[:5]]}"
                        )
                    else:
                        print(f"[info] No sentiment files found in {SENTIMENT_DIR}")
                raise FileNotFoundError(
                    "No sentiment data found - sentiment analysis may not have completed yet"
                )

        print(f"[loading] Sentiment data: {sent_path.name}")
        sentiment_data = json.loads(sent_path.read_text(encoding="utf-8"))
        base = sentiment_data.get("source", sent_path.stem)

        print(f"[generating] Timeline data (bin_size={args.bin_size}s)...")
        timeline_data = generate_timeline_data(sentiment_data, args.bin_size)

        # Build payload
        payload = {
            "source": base,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "bin_size_seconds": args.bin_size,
            "timeline": timeline_data,
        }

        # Add chart data if requested
        if args.format == "chart":
            print("[generating] Chart data...")
            chart_data = generate_chart_data(sentiment_data)
            payload["chart_data"] = chart_data

        # Write output
        OUTPUTS_DIR.mkdir(exist_ok=True)
        output_name = (
            f"{base}.timeline" if args.format == "json" else f"{base}.chart_data"
        )
        js_path = OUTPUTS_DIR / f"{output_name}.json"

        js_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print(f"[done] Timeline JSON -> {js_path}")

        if timeline_data:
            print(
                f"[summary] {timeline_data.get('total_bins', 0)} time bins, {timeline_data.get('total_transitions', 0)} transitions"
            )
            print(f"\n[usage] Use this JSON with visualization libraries:")
            print("  - Chart.js (JavaScript)")
            print("  - D3.js (JavaScript)")
            print("  - Plotly (Python/JavaScript)")
            print("  - Recharts (React)")

    except FileNotFoundError as e:
        print(f"[warn] {e}")
        print(
            "[info] This is not critical - sentiment timeline requires sentiment analysis to complete first"
        )
        print(
            "[info] You can run this script manually later after sentiment analysis completes"
        )
        sys.exit(0)  # Exit gracefully, don't fail the pipeline
    except Exception as e:
        print(f"[error] Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
