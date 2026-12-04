#!/usr/bin/env python3
# -----------------------------------------------------------------------
# run_all3.py
# -----------------------------------------------------------------------
"""
run_all.py

One-click pipeline runner that executes, in order:
  1) Optional transcription for provided inputs/URLs (transcribe_files.py)
  2) Summarization of the latest transcript (summarize_latest_hf.py)
  3) Dialogue sentiment + emotion analysis (analyze_dialogue_sentiment.py)
  4) Post insights generation (post_insights.py)
  5) Keyword cloud generation (keyword_cloud.py)
  6) Sentiment timeline aggregation (sentiment_timeline.py)
  7) Dashboard export bundling (dashboard_exporter.py)
  8) Optional: consolidate all outputs to single directory

All steps write their artefacts to disk so downstream dashboards can stay in sync.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _format_command(cmd: list[str]) -> str:
    return " ".join(str(part) for part in cmd)


def run_step(
    step_label: str, title: str, cmd: list[str], delay: float, allow_fail: bool = False
) -> float:
    """Execute a pipeline step with consistent logging and optional delay."""
    print(f"\n[{step_label}] {title} — starting…")
    print(f"    ↳ {_format_command(cmd)}")
    start = time.perf_counter()
    try:
        subprocess.run(cmd, check=True)
        duration = time.perf_counter() - start
        print(f"[{step_label}] {title} — ✓ finished in {duration:.1f}s")
    except subprocess.CalledProcessError as exc:
        duration = time.perf_counter() - start
        if allow_fail:
            print(
                f"[{step_label}] {title} — ⚠ completed with issues in {duration:.1f}s (continuing)"
            )
            print(f"    details: {exc}")
        else:
            print(f"[{step_label}] {title} — ✗ failed after {duration:.1f}s")
            raise
    time.sleep(max(delay, 0.0))
    return time.perf_counter() - start


def detect_language_from_transcript(transcripts_dir: Path) -> str:
    """Detect language from the latest transcript"""
    try:
        json_files = list(transcripts_dir.rglob("*.json"))
        if not json_files:
            return "auto"

        latest = max(json_files, key=lambda p: p.stat().st_mtime)
        data = __import__("json").loads(latest.read_text(encoding="utf-8"))
        segments = data.get("segments", [])[:20]  # Sample first 20 segments

        if not segments:
            return "auto"

        # Simple language detection
        import re

        nl_words = {
            "en",
            "het",
            "een",
            "hij",
            "zij",
            "wij",
            "jullie",
            "niet",
            "wel",
            "maar",
            "als",
            "dan",
            "dus",
            "dat",
            "deze",
            "dit",
            "daar",
            "hier",
            "ik",
            "jij",
            "u",
            "ben",
            "is",
            "zijn",
            "hebben",
            "heeft",
        }

        sample_text = " ".join(s.get("text", "") for s in segments).lower()
        words = re.findall(r"[A-Za-zÀ-ÿ]+", sample_text)
        if not words:
            return "auto"

        hits = sum(1 for w in words if w in nl_words)
        ratio = hits / len(words) if words else 0

        detected = "nl" if ratio >= 0.25 else "en"
        print(f"[auto-detect] Language detected: {detected} (NL ratio: {ratio:.2%})")
        return detected
    except Exception as e:
        print(f"[warn] Language detection failed: {e}, using auto")
        return "auto"


def consolidate_outputs(target_dir: Path, project_root: Path):
    """Move all pipeline outputs to a single directory"""
    target_dir.mkdir(parents=True, exist_ok=True)

    source_dirs = {
        "transcripts": project_root / "transcripts",
        "summaries": project_root / "summaries",
        "sentiment_analysis": project_root / "sentiment_analysis",
        "insights": project_root / "outputs" / "insights",
        "analysis": project_root / "outputs" / "analysis",
        "dashboard_data": project_root / "dashboard_data",
    }

    for subdir_name, source_path in source_dirs.items():
        if source_path.exists():
            dest_path = target_dir / subdir_name
            if dest_path.exists():
                shutil.rmtree(dest_path)
            shutil.copytree(source_path, dest_path)
            print(f"[consolidate] Copied {source_path.name}/ → {dest_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the full pipeline (excluding app_showcase)"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Optional files or URLs to transcribe first. If omitted, uses latest transcript for summarization.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing transcript files to process (overrides default transcripts/ dir)",
    )
    parser.add_argument(
        "--lang",
        choices=["auto", "en", "nl"],
        default="auto",
        help="Language hint (auto=en/nl auto-detect, en=force English, nl=force Dutch). Default: auto",
    )
    parser.add_argument(
        "--emotion",
        action="store_true",
        help="Enable emotion detection in sentiment analysis (slower)",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU for sentiment/emotion analysis",
    )
    parser.add_argument(
        "--skip-keyword",
        action="store_true",
        help="Skip keyword cloud generation",
    )
    parser.add_argument(
        "--skip-timeline",
        action="store_true",
        help="Skip sentiment timeline generation",
    )
    parser.add_argument(
        "--timeline-bin-size",
        type=int,
        default=60,
        help="Time bin size in seconds for sentiment timeline (default: 60)",
    )
    parser.add_argument(
        "--step-delay",
        type=float,
        default=2.0,
        help="Delay in seconds between pipeline steps to allow I/O flush (default: 2.0)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./pipeline_output"),
        help="Consolidate all outputs into this directory after pipeline completes",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent

    if args.input_dir:
        transcripts_dir = args.input_dir.resolve()
        print(f"[info] Using custom transcript directory: {transcripts_dir}")
    else:
        transcripts_dir = project_root / "transcripts"
    pipeline_start = time.perf_counter()
    step_delay = max(args.step_delay, 0.0)
    step_stats: list[tuple[str, str, float]] = []

    # Determine language - auto-detect if needed
    if args.lang == "auto":
        # If we have inputs, wait for transcription then detect
        # Otherwise detect from existing transcripts
        if args.inputs:
            # Will detect after transcription
            lang_for_scripts = "auto"
        else:
            # Detect from existing transcript
            detected_lang = detect_language_from_transcript(transcripts_dir)
            lang_for_scripts = detected_lang if detected_lang != "auto" else "en"
    else:
        # Use explicit language
        lang_for_scripts = args.lang

    # 1) Optional transcription
    latest_transcript_base = None
    if args.inputs:
        print(f"\n[step 1] Transcription — processing {len(args.inputs)} input(s)")
        step_start = time.perf_counter()
        for idx, item in enumerate(args.inputs, 1):
            # Trim whitespace from URLs/files (fixes issue with spaces before URLs)
            cleaned_item = item.strip()
            label = f"step 1.{idx}"
            title = f"Transcribe source {idx}/{len(args.inputs)}"
            cmd = [
                sys.executable,
                str(project_root / "transcribe_files.py"),
                cleaned_item,
            ]
            run_step(label, title, cmd, delay=0.6)
        transcription_duration = time.perf_counter() - step_start
        time.sleep(step_delay)
        step_stats.append(
            (
                "step 1",
                "Transcription (all inputs)",
                transcription_duration + step_delay,
            )
        )

        # Find the latest transcript that was just created
        if transcripts_dir.exists():
            json_files = list(transcripts_dir.rglob("*.json"))
            txt_files = list(transcripts_dir.rglob("*.txt"))
            all_files = json_files + txt_files
            if all_files:
                latest_file = max(all_files, key=lambda p: p.stat().st_mtime)
                latest_transcript_base = latest_file.stem
                print(f"[info] Latest transcript: {latest_file.name}")

        # Auto-detect language from newly transcribed file if lang is auto
        if args.lang == "auto":
            detected_lang = detect_language_from_transcript(transcripts_dir)
            lang_for_scripts = detected_lang if detected_lang != "auto" else "en"
            print(f"[info] Auto-detected language: {lang_for_scripts}")
    else:
        print("\n[step 1] Transcription — skipped (no new inputs)")
        step_stats.append(("step 1", "Transcription (skipped)", 0.0))
        # Auto-detect from existing transcript if lang is auto
        if args.lang == "auto":
            detected_lang = detect_language_from_transcript(transcripts_dir)
            lang_for_scripts = detected_lang if detected_lang != "auto" else "en"
            print(f"[info] Auto-detected language: {lang_for_scripts}")

    # 2) Summarization (uses latest transcript internally)
    # print("\n[step 2] Preparing summarization input files…")
    # time.sleep(0.8)  # Allow filesystem to settle
    # summarize_cmd = [
    #   sys.executable,
    # str(project_root / "summarize_transcript.py"),
    # ]
    # duration = run_step("step 2", "Summarization", summarize_cmd, step_delay)
    # step_stats.append(("step 2", "Summarization", duration))

    # 3) Sentiment analysis
    sentiment_cmd = [
        sys.executable,
        str(project_root / "analyze_dialogue_sentiment.py"),
    ]
    if args.emotion:
        sentiment_cmd.append("--emotion")
    if args.cpu_only:
        sentiment_cmd.append("--cpu-only")
    duration = run_step(
        "step 3", "Dialogue sentiment & emotion analysis", sentiment_cmd, step_delay
    )
    step_stats.append(("step 3", "Sentiment analysis", duration))

    # 4) Post insights
    insights_cmd = [
        sys.executable,
        str(project_root / "post_insights.py"),
    ]
    if args.cpu_only:
        insights_cmd.append("--cpu-only")
    duration = run_step("step 4", "Insights generation", insights_cmd, step_delay)
    step_stats.append(("step 4", "Post insights", duration))

    # 5) Keyword cloud generation
    if not args.skip_keyword:
        keyword_cmd = [
            sys.executable,
            str(project_root / "keyword_cloud.py"),
            "--lang",
            lang_for_scripts,
        ]
        duration = run_step(
            "step 5", "Keyword cloud generation", keyword_cmd, step_delay
        )
        step_stats.append(("step 5", "Keyword cloud", duration))
    else:
        print("\n[step 5] Keyword cloud generation — skipped (--skip-keyword)")
        step_stats.append(("step 5", "Keyword cloud (skipped)", 0.0))

    # 6) Sentiment timeline visualization
    if not args.skip_timeline:
        print("\n[step 6] Preparing sentiment timeline inputs…")
        time.sleep(1.0)
        timeline_cmd = [
            sys.executable,
            str(project_root / "sentiment_timeline.py"),
            "--bin-size",
            str(args.timeline_bin_size),
            "--format",
            "chart",
        ]
        try:
            duration = run_step(
                "step 6",
                "Sentiment timeline aggregation",
                timeline_cmd,
                step_delay,
                allow_fail=True,
            )
            step_stats.append(("step 6", "Sentiment timeline", duration))
        except subprocess.CalledProcessError:
            step_stats.append(("step 6", "Sentiment timeline (failed)", 0.0))
    else:
        print("\n[step 6] Sentiment timeline — skipped (--skip-timeline)")
        step_stats.append(("step 6", "Sentiment timeline (skipped)", 0.0))

    # 7) Dashboard exports (last, as it aggregates all previous outputs)
    dashboard_cmd = [sys.executable, str(project_root / "dashboard_exporter.py")]
    duration = run_step("step 7", "Dashboard data export", dashboard_cmd, delay=0.0)
    step_stats.append(("step 7", "Dashboard export", duration))

    total_runtime = time.perf_counter() - pipeline_start

    print("\n[done] Pipeline complete. Outputs:")
    if args.output_dir:
        print(f"- All outputs consolidated in: {args.output_dir}/")
    else:
        print("- transcripts/  (TXT/JSON/SRT/VTT)")
        print("- summaries/    (*.summary.md, *.summary.json)")
        print("- sentiment_analysis/ (*.sentiment.json)")
        print("- outputs/insights/ (post_insights JSON)")
        print("- outputs/analysis/ (keyword_cloud, timeline, comparison JSON/MD)")
        print("- dashboard_data/ (CSV, SQLite, dashboard_data.json, Excel)")
    print(
        f"\n[language] Used language: {lang_for_scripts} (from {'auto-detection' if args.lang == 'auto' else '--lang flag'})"
    )
    print(f"[timing] Total pipeline time: {total_runtime:.1f}s (including waits)")
    if step_stats:
        print("[timing] Step breakdown:")
        for label, title, duration in step_stats:
            print(f"    {label:<10} {title:<35} {duration:>6.1f}s")
    print("\nNote: Use compare_transcripts.py separately to compare two transcripts.")


if __name__ == "__main__":
    main()
