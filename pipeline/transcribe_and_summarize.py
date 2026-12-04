# ----------------------------------------------------------------------
# transcribe_and_summarize.py
# ----------------------------------------------------------------------


"""
Combined transcription and summarization script.
Interactive interface to:
1. Select video/audio file from uploads folder
2. Choose number of speakers (or auto-detect)
3. Transcribe with speaker diarization
4. Automatically generate summary
Outputs JSON only for both transcription and summary.
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Import from summarize_transcript
from summarize_transcript import (
    extract_text_from_json,
    find_latest_json,
    load_json_transcript,
    summarize_text,
)

# Import from transcribe_files
from transcribe_files import process_item


def list_upload_files() -> list[Path]:
    """List all video/audio files in uploads directory."""
    uploads_dir = Path("uploads")
    if not uploads_dir.exists():
        return []

    # Supported formats
    extensions = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".flac"}

    files = []
    for ext in extensions:
        files.extend(uploads_dir.glob(f"*{ext}"))
        files.extend(uploads_dir.glob(f"*{ext.upper()}"))

    return sorted(files)


def select_file() -> Optional[Path]:
    """Interactive file selection from uploads folder."""
    files = list_upload_files()

    if not files:
        print("\n[error] No video/audio files found in 'uploads/' directory")
        print("[info] Please place your video/audio files in the 'uploads/' folder")
        return None

    print("\n" + "=" * 60)
    print("SELECT VIDEO/AUDIO FILE")
    print("=" * 60)
    print("\nAvailable files in 'uploads/' folder:\n")

    for i, file in enumerate(files, 1):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"  [{i}] {file.name} ({size_mb:.1f} MB)")

    print(f"\n  [0] Enter custom file path or YouTube URL")
    print()

    while True:
        try:
            choice = input("Select file number (or 0 for custom path/URL): ").strip()

            if choice == "0":
                custom_path = input("Enter file path or YouTube URL: ").strip()
                if not custom_path:
                    print("[error] No path provided")
                    continue
                return custom_path

            choice_num = int(choice)
            if 1 <= choice_num <= len(files):
                selected = files[choice_num - 1]
                print(f"\n[selected] {selected.name}\n")
                return selected
            else:
                print(f"[error] Please enter a number between 1 and {len(files)}")
        except ValueError:
            print("[error] Please enter a valid number")
        except KeyboardInterrupt:
            print("\n\n[info] Cancelled by user")
            return None


def select_speakers():
    """Interactive speaker selection. Returns tuple (enable_diar, num_speakers)."""
    print("\n" + "=" * 60)
    print("SPEAKER DIARIZATION")
    print("=" * 60)
    print("\nOptions:")
    print("  [1] Single speaker (no diarization)")
    print("  [2] Two speakers")
    print("  [3] Three speakers")
    print("  [4] Four speakers")
    print("  [5] Custom number")
    print("  [6] Auto-detect number of speakers")
    print()

    while True:
        try:
            choice = input("Select option: ").strip()

            if choice == "1":
                print("\n[selected] Single speaker (no diarization)\n")
                return (False, None)  # Disable diarization

            if choice in ["2", "3", "4"]:
                num = int(choice)
                print(f"\n[selected] {num} speakers\n")
                return (True, num)  # Enable diarization, fixed number

            if choice == "5":
                while True:
                    try:
                        num = int(input("Enter number of speakers: ").strip())
                        if num < 1:
                            print("[error] Number must be at least 1")
                            continue
                        if num > 10:
                            print(
                                "[warning] More than 10 speakers may be slow. Continue? (y/n): ",
                                end="",
                            )
                            if input().strip().lower() != "y":
                                continue
                        print(f"\n[selected] {num} speakers\n")
                        return (True, num)  # Enable diarization, fixed number
                    except ValueError:
                        print("[error] Please enter a valid number")

            if choice == "6":
                print("\n[selected] Auto-detect speakers\n")
                return (True, None)  # Enable diarization, auto-detect

            print("[error] Please enter a number between 1 and 6")
        except KeyboardInterrupt:
            print("\n\n[info] Cancelled by user")
            return (False, None)


def save_summary_json(
    summary: str, transcript_data: dict, json_path: Path
) -> Optional[Path]:
    """Save summary as JSON file."""
    # Define the correct path FIRST
    summaries_dir = Path("/opt/dagster/app/summaries")
    summaries_dir.mkdir(parents=True, exist_ok=True)

    output_path = summaries_dir / f"{json_path.stem}_summary.json"

    # Build summary JSON with metadata
    summary_data = {
        "source_file": json_path.name,
        "source_transcript": str(json_path),
        "generated_at": datetime.now().isoformat(),
        "summary": summary,
        "metadata": {
            "num_segments": len(transcript_data.get("segments", [])),
            "duration": transcript_data.get("duration"),
            "speakers": list(
                set(
                    seg.get("speaker")
                    for seg in transcript_data.get("segments", [])
                    if seg.get("speaker")
                )
            ),
        },
    }

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        return output_path
    except Exception as e:
        print(f"[error] Failed to save summary JSON: {e}")
        return None


def summarize_transcript(json_path: Path):
    """Summarize a specific transcript JSON file."""
    print("\n" + "=" * 60)
    print("GENERATING SUMMARY")
    print("=" * 60 + "\n")

    # Load transcript
    data = load_json_transcript(json_path)
    if not data:
        print("[error] Could not load transcript")
        return False, None

    print(f"[file] Processing: {json_path.name}\n")

    # Extract text
    print("[extract] Extracting text from transcript...")
    text = extract_text_from_json(data)
    if not text:
        print("[error] No text found in transcript")
        return False, None

    print(f"[extract] ✓ Extracted {len(text)} characters\n")

    # Generate summary
    print("[summarize] Generating summary...")
    summary = summarize_text(text, max_length=150, min_length=80, use_rag=False)

    if not summary:
        print("[error] Could not generate summary")
        return False, None

    print(f"[summarize] ✓ Summary generated ({len(summary)} chars)\n")

    # Display summary
    print("=" * 60)
    print("SUMMARY:")
    print("=" * 60)
    print(summary)
    print("=" * 60 + "\n")

    # Save summary as JSON only
    summary_path = save_summary_json(summary, data, json_path)

    if summary_path:
        print(f"\n[complete] ✓ Summary saved!")
        print(f"  JSON: {summary_path}")
        return True, summary_path
    else:
        print("\n[error] Failed to save summary\n")
        return False, None


def main():
    """Main interactive workflow."""
    print("\n" + "=" * 60)
    print("TRANSCRIPTION & SUMMARIZATION PIPELINE")
    print("=" * 60)
    print("\nThis script will:")
    print("  1. Transcribe your video/audio with speaker diarization")
    print("  2. Automatically generate a summary")
    print("  3. Output JSON files only")
    print()

    # Step 1: Select file
    file_path = select_file()
    if not file_path:
        print("[error] No file selected. Exiting.")
        return

    # Step 2: Select speakers
    enable_diar, num_speakers = select_speakers()

    # Step 3: Transcribe
    print("\n" + "=" * 60)
    print("TRANSCRIBING")
    print("=" * 60 + "\n")

    try:
        # Convert Path to string for process_item
        file_str = str(file_path) if isinstance(file_path, Path) else file_path

        # For auto-detect, we need to call transcribe_long_wav directly
        # because process_item only enables diarization if num_speakers is not None
        if enable_diar and num_speakers is None:
            # Auto-detect: need to call transcribe_long_wav directly
            import tempfile

            from transcribe_files import (
                enhance_audio,
                to_wav_16k_mono,
                transcribe_long_wav,
                write_json,
            )

            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                p = Path(file_str).expanduser().resolve()

                # Extract audio if video
                if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
                    audio = tmp / (p.stem + ".mp3")
                    print(f"[extract] extracting audio from {p.name} -> {audio.name}")
                    import subprocess

                    cmd = [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(p),
                        "-vn",
                        "-acodec",
                        "libmp3lame",
                        "-q:a",
                        "2",
                        str(audio),
                    ]
                    subprocess.run(
                        cmd,
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    stem = p.stem
                else:
                    audio = p
                    stem = p.stem

                # Convert to WAV
                wav_temp = tmp / f"{stem}.temp.wav"
                print(f"[norm] {audio.name} -> {wav_temp.name}")
                to_wav_16k_mono(audio, wav_temp)

                # Enhance
                wav = tmp / f"{stem}.16kmono.wav"
                print(f"[enhance] Enhancing audio...")
                enhance_audio(wav_temp, wav)

                # Transcribe with auto-detect
                sentences = transcribe_long_wav(
                    wav,
                    lang="en",
                    chunk_len=None,
                    overlap=5.0,
                    enable_diarization=True,  # Enable diarization
                    num_speakers=None,  # Auto-detect
                )

                # Write output - JSON only
                base = Path(stem)
                write_json(base, sentences)
        else:
            # Fixed number or no diarization: use process_item
            process_item(file_str, num_speakers=num_speakers if enable_diar else None)

    except Exception as e:
        print(f"\n[error] Transcription failed: {e}")
        import traceback

        traceback.print_exc()
        return

    # Step 4: Find the generated transcript
    print("\n" + "=" * 60)
    print("FINDING TRANSCRIPT")
    print("=" * 60 + "\n")

    json_path = find_latest_json()
    if not json_path:
        print("[error] Could not find generated transcript")
        print("[info] Transcription may have failed")
        return

    print(f"[found] {json_path.name}\n")

    # Step 5: Summarize
    success, summary_path = summarize_transcript(json_path)

    if success:
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE!")
        print("=" * 60)
        print("\nOutput files (JSON only):")
        print(f"  Transcript: {json_path}")
        print(f"  Summary:    {summary_path}")
        print()
    else:
        print("\n[warning] Transcription completed but summarization failed")
        print(f"[info] Transcript is available at: {json_path}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Transcribe and summarize audio/video")
    parser.add_argument("file", nargs="?", help="File path or YouTube URL")
    parser.add_argument(
        "--speakers",
        type=str,
        default=None,
        help="Number of speakers: 1=no diarization, 2-5=fixed, 6=auto-detect",
    )
    parser.add_argument("--no-summary", action="store_true", help="Skip summarization")

    args = parser.parse_args()

    # Non-interactive mode if file is provided
    if args.file:
        file_path = args.file

        # Parse speakers argument (matches interactive menu options)
        if args.speakers is None:
            # Default: no diarization
            enable_diar, num_speakers = False, None
        elif args.speakers == "1":
            enable_diar, num_speakers = False, None  # Single speaker, no diarization
        elif args.speakers in ["2", "3", "4", "5"]:
            enable_diar, num_speakers = True, int(args.speakers)
        elif args.speakers == "6" or args.speakers.lower() == "auto":
            enable_diar, num_speakers = True, None  # Auto-detect
        else:
            try:
                num = int(args.speakers)
                enable_diar, num_speakers = True, num
            except ValueError:
                print(
                    f"[warn] Invalid --speakers value: {args.speakers}, using no diarization"
                )
                enable_diar, num_speakers = False, None

        print(f"[info] File: {file_path}")
        print(f"[info] Diarization: {'enabled' if enable_diar else 'disabled'}")
        if enable_diar:
            print(f"[info] Speakers: {num_speakers if num_speakers else 'auto-detect'}")

        # Run transcription
        print("\n" + "=" * 60)
        print("TRANSCRIBING")
        print("=" * 60 + "\n")

        try:
            from transcribe_files import process_item

            # process_item expects num_speakers=None for no diarization
            # or num_speakers=N for diarization with N speakers
            # or num_speakers=None with enable_diar=True for auto-detect

            if enable_diar:
                process_item(file_path, num_speakers=num_speakers)
            else:
                process_item(file_path, num_speakers=None)

        except Exception as e:
            print(f"\n[error] Transcription failed: {e}")
            import traceback

            traceback.print_exc()
            sys.exit(1)

        # Find transcript and summarize (unless --no-summary)
        if not args.no_summary:
            print("\n" + "=" * 60)
            print("FINDING TRANSCRIPT")
            print("=" * 60 + "\n")

            json_path = find_latest_json()
            if json_path:
                print(f"[found] {json_path.name}\n")
                success, summary_path = summarize_transcript(json_path)
                if success:
                    print("\n[complete] Transcription and summarization done!")
                else:
                    print(
                        "\n[warning] Summarization failed, but transcript is available"
                    )
            else:
                print("[error] Could not find generated transcript")
        else:
            print("\n[complete] Transcription done (summarization skipped)")

        sys.exit(0)

    else:
        # Interactive mode
        try:
            main()
        except KeyboardInterrupt:
            print("\n\n[info] Interrupted by user. Exiting.\n")
            sys.exit(0)
        except Exception as e:
            print(f"\n[error] Unexpected error: {e}")
            import traceback

            traceback.print_exc()
            sys.exit(1)
