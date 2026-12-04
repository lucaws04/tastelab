#!/usr/bin/env python3
# dashboard_exporter.py
#
# Export sentiment analysis results to various formats for dashboard integration
# - CSV export voor Excel/Google Sheets
# - JSON API format
# - SQLite database
# - Dashboard-ready data structures

import csv
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from post_insights import OUTPUTS_DIR

SENTIMENT_DIR = Path("/opt/dagster/app/sentiment_analysis")
OUTPUTS_DIR = Path("/opt/dagster/app/OUTPUTS/analysis")

DEFAULT_EMOTIONS = [
    "neutral",
    "confused",
    "happy",
    "sad",
    "angry",
    "worried",
    "confident",
    "curious",
    "surprised",
    "disgusted",
    "hopeful",
    "grateful",
    "empathetic",
    "motivated",
    "relieved",
    "bored",
    "conflicted",
]


def collect_emotion_labels(data: List[Dict[str, Any]]) -> List[str]:
    """Collect all emotion labels present across analyses, preserving order."""
    ordered = list(DEFAULT_EMOTIONS)
    seen = set(ordered)

    for item in data:
        summary = item.get("summary", {})
        for container in (
            "emotion_counts",
            "emotion_percentages",
            "primary_emotion_counts",
        ):
            for emotion in summary.get(container, {}).keys():
                if emotion not in seen:
                    seen.add(emotion)
                    ordered.append(emotion)

    return ordered


def aggregate_emotion_totals(
    data: List[Dict[str, Any]], key: str, emotion_labels: List[str]
) -> Dict[str, float]:
    """Aggregate totals for a given emotion metric key across all analyses."""
    totals: Dict[str, float] = {emotion: 0.0 for emotion in emotion_labels}

    for item in data:
        values = item.get("summary", {}).get(key, {})
        for emotion, value in values.items():
            if emotion not in totals:
                totals[emotion] = 0.0
            try:
                totals[emotion] += float(value)
            except (TypeError, ValueError):
                continue

    return {emotion: round(totals.get(emotion, 0.0), 3) for emotion in emotion_labels}


def format_emotion_mix(emotions: List[Dict[str, Any]]) -> str:
    """Create a compact string representation of emotion mixtures."""
    if not emotions:
        return ""

    parts = []
    for entry in emotions:
        label = entry.get("emotion") or entry.get("label") or ""
        score = entry.get("score")
        if label is None:
            continue
        if isinstance(score, (int, float)):
            parts.append(f"{label}:{score:.3f}")
        else:
            parts.append(str(label))
    return "; ".join(parts)


def load_all_sentiment_data() -> List[Dict[str, Any]]:
    """Laad alle sentiment analyse bestanden"""
    results = []

    if not SENTIMENT_DIR.exists():
        print(f"[error] Sentiment directory not found: {SENTIMENT_DIR}")
        return results

    for json_file in SENTIMENT_DIR.rglob("*.sentiment.json"):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            results.append(data)
            print(f"[loaded] {json_file.stem}")
        except Exception as e:
            print(f"[error] Failed to load {json_file}: {e}")

    return results


def export_to_csv(data: List[Dict[str, Any]]):
    """Export naar CSV voor Excel/Google Sheets"""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    emotion_labels = collect_emotion_labels(data)

    summary_rows: List[Dict[str, Any]] = []
    timeline_rows: List[Dict[str, Any]] = []

    for item in data:
        source = item.get("source", "unknown")
        analyzed_at = item.get("analyzed_at", "")
        summary = item.get("summary", {})
        emotion_counts = summary.get("emotion_counts", {})
        emotion_percentages = summary.get("emotion_percentages", {})
        primary_counts = summary.get("primary_emotion_counts", {})
        multi_info = summary.get("multi_emotion_segments", {})
        questions_info = summary.get("questions_detected", {})
        actions_info = summary.get("action_items_detected", {})

        active_emotions = sum(1 for val in emotion_counts.values() if val)
        emotion_coverage = (
            (active_emotions / len(emotion_labels) * 100) if emotion_labels else 0.0
        )

        row = {
            "source": source,
            "analyzed_at": analyzed_at,
            "total_segments": summary.get("total_segments", 0),
            "dominant_emotion": summary.get("dominant_emotion", "neutral"),
            "multi_emotion_segments": multi_info.get("total", 0),
            "multi_emotion_percentage": round(multi_info.get("percentage", 0.0), 2),
            "questions_total": questions_info.get("total_questions", 0),
            "actions_total": actions_info.get("total_actions", 0),
            "active_emotions": active_emotions,
            "emotion_coverage_percentage": round(emotion_coverage, 2),
        }

        for emotion in emotion_labels:
            row[f"{emotion}_count"] = round(emotion_counts.get(emotion, 0.0), 3)
            row[f"{emotion}_primary_count"] = primary_counts.get(emotion, 0)
            row[f"{emotion}_percentage"] = round(
                emotion_percentages.get(emotion, 0.0), 2
            )

        summary_rows.append(row)

        for timeline_item in summary.get("timeline", []):
            emotions_mixed = timeline_item.get("emotions", [])
            timeline_rows.append(
                {
                    "source": source,
                    "time_seconds": timeline_item.get("time", 0.0),
                    "time_formatted": format_time(timeline_item.get("time", 0.0)),
                    "primary_emotion": timeline_item.get("emotion", "neutral"),
                    "confidence": round(timeline_item.get("confidence", 0.0), 3),
                    "emotion_mix": format_emotion_mix(emotions_mixed),
                    "emotion_vector": json.dumps(
                        timeline_item.get("vector", {}), ensure_ascii=False
                    ),
                    "text_preview": timeline_item.get("text", "")[:100],
                }
            )

    summary_csv = OUTPUTS_DIR / "sentiment_summary.csv"
    timeline_csv = OUTPUTS_DIR / "sentiment_timeline.csv"

    summary_headers = [
        "source",
        "analyzed_at",
        "total_segments",
        "dominant_emotion",
        "multi_emotion_segments",
        "multi_emotion_percentage",
        "questions_total",
        "actions_total",
        "active_emotions",
        "emotion_coverage_percentage",
    ]
    for emotion in emotion_labels:
        summary_headers.extend(
            [
                f"{emotion}_count",
                f"{emotion}_primary_count",
                f"{emotion}_percentage",
            ]
        )

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        if summary_rows:
            writer = csv.DictWriter(f, fieldnames=summary_headers)
            writer.writeheader()
            writer.writerows(summary_rows)

    timeline_headers = [
        "source",
        "time_seconds",
        "time_formatted",
        "primary_emotion",
        "confidence",
        "emotion_mix",
        "emotion_vector",
        "text_preview",
    ]

    with open(timeline_csv, "w", newline="", encoding="utf-8") as f:
        if timeline_rows:
            writer = csv.DictWriter(f, fieldnames=timeline_headers)
            writer.writeheader()
            writer.writerows(timeline_rows)

    print(f"[csv] Summary: {summary_csv}")
    print(f"[csv] Timeline: {timeline_csv}")


def export_to_sqlite(data: List[Dict[str, Any]]):
    """Export naar SQLite database"""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    db_path = OUTPUTS_DIR / "sentiment_analysis.db"

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    cursor = conn.cursor()

    emotion_labels = collect_emotion_labels(data)

    cursor.executescript(
        """
        DROP TABLE IF EXISTS summary_emotions;
        DROP TABLE IF EXISTS timeline;
        DROP TABLE IF EXISTS multi_emotion_segments;
        DROP TABLE IF EXISTS questions;
        DROP TABLE IF EXISTS actions;
        DROP TABLE IF EXISTS summaries;
    """
    )

    cursor.execute(
        """
        CREATE TABLE summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            analyzed_at TEXT,
            total_segments INTEGER,
            dominant_emotion TEXT,
            multi_emotion_segments INTEGER,
            multi_emotion_percentage REAL,
            active_emotions INTEGER,
            emotion_coverage_percentage REAL,
            questions_total INTEGER,
            actions_total INTEGER
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE summary_emotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            summary_id INTEGER NOT NULL,
            emotion TEXT NOT NULL,
            weight_count REAL,
            primary_count REAL,
            percentage REAL,
            FOREIGN KEY(summary_id) REFERENCES summaries(id) ON DELETE CASCADE
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE timeline (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            summary_id INTEGER NOT NULL,
            time_seconds REAL,
            time_formatted TEXT,
            primary_emotion TEXT,
            confidence REAL,
            emotions_json TEXT,
            vector_json TEXT,
            text_preview TEXT,
            FOREIGN KEY(summary_id) REFERENCES summaries(id) ON DELETE CASCADE
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE multi_emotion_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            summary_id INTEGER NOT NULL,
            time_seconds REAL,
            time_formatted TEXT,
            emotions_json TEXT,
            text_preview TEXT,
            FOREIGN KEY(summary_id) REFERENCES summaries(id) ON DELETE CASCADE
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            summary_id INTEGER NOT NULL,
            position REAL,
            confidence REAL,
            question TEXT,
            FOREIGN KEY(summary_id) REFERENCES summaries(id) ON DELETE CASCADE
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            summary_id INTEGER NOT NULL,
            position REAL,
            confidence REAL,
            action TEXT,
            FOREIGN KEY(summary_id) REFERENCES summaries(id) ON DELETE CASCADE
        )
    """
    )

    for item in data:
        source = item.get("source", "unknown")
        analyzed_at = item.get("analyzed_at", "")
        summary = item.get("summary", {})
        emotion_counts = summary.get("emotion_counts", {})
        emotion_percentages = summary.get("emotion_percentages", {})
        primary_counts = summary.get("primary_emotion_counts", {})
        multi_info = summary.get("multi_emotion_segments", {})
        questions_info = summary.get("questions_detected", {})
        actions_info = summary.get("action_items_detected", {})

        active_emotions = sum(1 for val in emotion_counts.values() if val)
        emotion_coverage = (
            (active_emotions / len(emotion_labels) * 100) if emotion_labels else 0.0
        )

        cursor.execute(
            """
            INSERT INTO summaries (
                source, analyzed_at, total_segments, dominant_emotion,
                multi_emotion_segments, multi_emotion_percentage,
                active_emotions, emotion_coverage_percentage,
                questions_total, actions_total
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                source,
                analyzed_at,
                summary.get("total_segments", 0),
                summary.get("dominant_emotion", "neutral"),
                multi_info.get("total", 0),
                multi_info.get("percentage", 0.0),
                active_emotions,
                emotion_coverage,
                questions_info.get("total_questions", 0),
                actions_info.get("total_actions", 0),
            ),
        )

        summary_id = cursor.lastrowid

        for emotion in emotion_labels:
            cursor.execute(
                """
                INSERT INTO summary_emotions (
                    summary_id, emotion, weight_count, primary_count, percentage
                ) VALUES (?, ?, ?, ?, ?)
            """,
                (
                    summary_id,
                    emotion,
                    float(emotion_counts.get(emotion, 0.0)),
                    float(primary_counts.get(emotion, 0.0)),
                    float(emotion_percentages.get(emotion, 0.0)),
                ),
            )

        for timeline_item in summary.get("timeline", []):
            time_value = float(timeline_item.get("time", 0.0))
            cursor.execute(
                """
                INSERT INTO timeline (
                    summary_id, time_seconds, time_formatted,
                    primary_emotion, confidence, emotions_json,
                    vector_json, text_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    summary_id,
                    time_value,
                    format_time(time_value),
                    timeline_item.get("emotion", "neutral"),
                    float(timeline_item.get("confidence", 0.0)),
                    json.dumps(timeline_item.get("emotions", []), ensure_ascii=False),
                    json.dumps(timeline_item.get("vector", {}), ensure_ascii=False),
                    timeline_item.get("text", "")[:300],
                ),
            )

        for segment in multi_info.get("examples", []):
            time_value = float(segment.get("time", 0.0))
            cursor.execute(
                """
                INSERT INTO multi_emotion_segments (
                    summary_id, time_seconds, time_formatted, emotions_json, text_preview
                ) VALUES (?, ?, ?, ?, ?)
            """,
                (
                    summary_id,
                    time_value,
                    format_time(time_value),
                    json.dumps(segment.get("emotions", []), ensure_ascii=False),
                    segment.get("text", "")[:300],
                ),
            )

        for question in questions_info.get("questions_by_time", []):
            cursor.execute(
                """
                INSERT INTO questions (
                    summary_id, position, confidence, question
                ) VALUES (?, ?, ?, ?)
            """,
                (
                    summary_id,
                    float(question.get("position", 0.0)),
                    float(question.get("confidence", 0.0)),
                    question.get("question_text", ""),
                ),
            )

        for action in actions_info.get("actions_by_time", []):
            cursor.execute(
                """
                INSERT INTO actions (
                    summary_id, position, confidence, action
                ) VALUES (?, ?, ?, ?)
            """,
                (
                    summary_id,
                    float(action.get("position", 0.0)),
                    float(action.get("confidence", 0.0)),
                    action.get("action_text", ""),
                ),
            )

    conn.commit()
    conn.close()

    print(f"[sqlite] Database: {db_path}")


def export_dashboard_json(data: List[Dict[str, Any]]):
    """Export naar dashboard-ready JSON format"""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    emotion_labels = collect_emotion_labels(data)

    dashboard_data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_analyses": len(data),
        "overview": {
            "total_segments": sum(
                item.get("summary", {}).get("total_segments", 0) for item in data
            ),
            "average_emotions": calculate_average_emotions(data),
            "emotion_labels": emotion_labels,
            "emotion_totals": aggregate_emotion_totals(
                data, "emotion_counts", emotion_labels
            ),
            "primary_emotion_totals": aggregate_emotion_totals(
                data, "primary_emotion_counts", emotion_labels
            ),
            "sources": [item.get("source", "unknown") for item in data],
        },
        "analyses": [],
    }

    for item in data:
        summary = item.get("summary", {})
        analysis = {
            "source": item.get("source", "unknown"),
            "analyzed_at": item.get("analyzed_at", ""),
            "summary": summary,
            "chart_data": {
                "emotion_percentages": summary.get("emotion_percentages", {}),
                "emotion_counts": summary.get("emotion_counts", {}),
                "primary_emotion_counts": summary.get("primary_emotion_counts", {}),
                "timeline": summary.get("timeline", []),
            },
        }
        dashboard_data["analyses"].append(analysis)

    json_path = OUTPUTS_DIR / "dashboard_data.json"
    json_path.write_text(
        json.dumps(dashboard_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[json] Dashboard data: {json_path}")


def export_pandas_excel(data: List[Dict[str, Any]]):
    """Export naar Excel met pandas (als beschikbaar)"""
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        emotion_labels = collect_emotion_labels(data)

        summary_rows: List[Dict[str, Any]] = []
        emotion_rows: List[Dict[str, Any]] = []
        timeline_rows: List[Dict[str, Any]] = []
        multi_rows: List[Dict[str, Any]] = []
        question_rows: List[Dict[str, Any]] = []
        action_rows: List[Dict[str, Any]] = []

        for item in data:
            source = item.get("source", "unknown")
            analyzed_at = item.get("analyzed_at", "")
            summary = item.get("summary", {})
            emotion_counts = summary.get("emotion_counts", {})
            emotion_percentages = summary.get("emotion_percentages", {})
            primary_counts = summary.get("primary_emotion_counts", {})
            multi_info = summary.get("multi_emotion_segments", {})
            questions_info = summary.get("questions_detected", {})
            actions_info = summary.get("action_items_detected", {})

            active_emotions = sum(1 for val in emotion_counts.values() if val)
            emotion_coverage = (
                (active_emotions / len(emotion_labels) * 100) if emotion_labels else 0.0
            )

            summary_row = {
                "Source": source,
                "Analyzed At": analyzed_at,
                "Total Segments": summary.get("total_segments", 0),
                "Dominant Emotion": summary.get("dominant_emotion", "neutral"),
                "Multi Emotion Segments": multi_info.get("total", 0),
                "Multi Emotion %": round(multi_info.get("percentage", 0.0), 2),
                "Questions Detected": questions_info.get("total_questions", 0),
                "Action Items Detected": actions_info.get("total_actions", 0),
                "Active Emotions": active_emotions,
                "Emotion Coverage %": round(emotion_coverage, 2),
            }

            for emotion in emotion_labels:
                summary_row[f"{emotion.title()} Count"] = round(
                    emotion_counts.get(emotion, 0.0), 3
                )
                summary_row[f"{emotion.title()} Primary"] = primary_counts.get(
                    emotion, 0
                )
                summary_row[f"{emotion.title()} %"] = round(
                    emotion_percentages.get(emotion, 0.0), 2
                )

                emotion_rows.append(
                    {
                        "Source": source,
                        "Emotion": emotion,
                        "Weight Count": round(emotion_counts.get(emotion, 0.0), 3),
                        "Primary Count": primary_counts.get(emotion, 0),
                        "Percentage": round(emotion_percentages.get(emotion, 0.0), 2),
                    }
                )

            summary_rows.append(summary_row)

            for timeline_item in summary.get("timeline", []):
                time_value = float(timeline_item.get("time", 0.0))
                timeline_rows.append(
                    {
                        "Source": source,
                        "Time (seconds)": time_value,
                        "Time (formatted)": format_time(time_value),
                        "Primary Emotion": timeline_item.get("emotion", "neutral"),
                        "Confidence": round(timeline_item.get("confidence", 0.0), 3),
                        "Emotion Mix": format_emotion_mix(
                            timeline_item.get("emotions", [])
                        ),
                        "Emotion Vector": json.dumps(
                            timeline_item.get("vector", {}), ensure_ascii=False
                        ),
                        "Text Preview": timeline_item.get("text", "")[:180],
                    }
                )

            for segment in multi_info.get("examples", []):
                time_value = float(segment.get("time", 0.0))
                multi_rows.append(
                    {
                        "Source": source,
                        "Time (seconds)": time_value,
                        "Time (formatted)": format_time(time_value),
                        "Emotions": format_emotion_mix(segment.get("emotions", [])),
                        "Text Preview": segment.get("text", "")[:180],
                    }
                )

            for question in questions_info.get("questions_by_time", []):
                question_rows.append(
                    {
                        "Source": source,
                        "Position": float(question.get("position", 0.0)),
                        "Confidence": round(question.get("confidence", 0.0), 3),
                        "Question": question.get("question_text", ""),
                    }
                )

            for action in actions_info.get("actions_by_time", []):
                action_rows.append(
                    {
                        "Source": source,
                        "Position": float(action.get("position", 0.0)),
                        "Confidence": round(action.get("confidence", 0.0), 3),
                        "Action": action.get("action_text", ""),
                    }
                )

        excel_path = OUTPUTS_DIR / "sentiment_analysis.xlsx"
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            pd.DataFrame(summary_rows).to_excel(
                writer, sheet_name="Summary", index=False
            )

            if emotion_rows:
                pd.DataFrame(emotion_rows).to_excel(
                    writer, sheet_name="Emotions", index=False
                )

            if timeline_rows:
                pd.DataFrame(timeline_rows).to_excel(
                    writer, sheet_name="Timeline", index=False
                )

            if multi_rows:
                pd.DataFrame(multi_rows).to_excel(
                    writer, sheet_name="Multi Emotions", index=False
                )

            if question_rows:
                pd.DataFrame(question_rows).to_excel(
                    writer, sheet_name="Questions", index=False
                )

            if action_rows:
                pd.DataFrame(action_rows).to_excel(
                    writer, sheet_name="Actions", index=False
                )

        print(f"[excel] Excel file: {excel_path}")

    except ImportError:
        print("[excel] pandas/openpyxl not available, skipping Excel export")
    except Exception as e:
        print(f"[excel] Error creating Excel file: {e}")


def calculate_average_emotions(data: List[Dict[str, Any]]) -> Dict[str, float]:
    """Bereken gemiddelde emoties over alle analyses"""
    if not data:
        return {}

    emotion_labels = collect_emotion_labels(data)
    totals = {emotion: 0.0 for emotion in emotion_labels}
    count = 0

    for item in data:
        percentages = item.get("summary", {}).get("emotion_percentages", {})
        if percentages:
            for emotion in emotion_labels:
                totals[emotion] += float(percentages.get(emotion, 0.0))
            count += 1

    if count > 0:
        return {
            emotion: round(totals.get(emotion, 0.0) / count, 2)
            for emotion in emotion_labels
        }

    return {emotion: 0.0 for emotion in emotion_labels}


def format_time(seconds: float) -> str:
    """Format tijd als HH:MM:SS"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def main():
    print("[start] Loading sentiment analysis data...")

    data = load_all_sentiment_data()
    if not data:
        print("[error] No sentiment data found")
        return

    print(f"[loaded] {len(data)} analyses")

    # Export to various formats
    print("\n[export] Creating dashboard exports...")

    export_to_csv(data)
    export_to_sqlite(data)
    export_dashboard_json(data)
    export_pandas_excel(data)

    print(f"\n[done] All exports saved to {OUTPUTS_DIR.resolve()}")
    print("\nAvailable formats:")
    print("- CSV files (Excel/Google Sheets compatible)")
    print("- SQLite database (for web apps)")
    print("- Dashboard JSON (for web dashboards)")
    print("- Excel file with multiple sheets")


if __name__ == "__main__":
    main()
