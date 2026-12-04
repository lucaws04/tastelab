#!/usr/bin/env python3
"""
Combined transcription and summarization script.
Interactive interface to:
1. Select video/audio file from uploads folder
2. Choose number of speakers (or auto-detect)
3. Transcribe with speaker diarization
4. Automatically generate summary

Copyright (c) 2026 Jeremy van Gorp
Licensed under the MIT License. See LICENSE for details.
"""

import sys
from pathlib import Path
from typing import Optional

# Import from transcribe_files
from transcribe_files import process_item, OUT_DIR as TRANSCRIPTS_DIR

# Import from summarize_transcript
from summarize_transcript import (
    find_latest_json,
    load_json_transcript,
    extract_text_from_json,
    summarize_text,
    save_summaries,
    create_dashboard_json,
    SUMMARIES_DIR,
    DASHBOARD_DIR
)
from collections import Counter


def list_upload_files() -> list[Path]:
    """List all video/audio files in uploads directory."""
    # Get uploads directory relative to script location
    script_dir = Path(__file__).parent
    uploads_dir = script_dir / "uploads"
    if not uploads_dir.exists():
        return []
    
    # Supported formats
    extensions = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".flac"}
    
    files = []
    seen_paths = set()  # Track seen files to avoid duplicates
    
    for ext in extensions:
        # Search for lowercase extension
        for file in uploads_dir.glob(f"*{ext}"):
            abs_path = file.resolve()
            if abs_path not in seen_paths:
                files.append(file)
                seen_paths.add(abs_path)
        
        # Search for uppercase extension (case-insensitive systems may find same files)
        for file in uploads_dir.glob(f"*{ext.upper()}"):
            abs_path = file.resolve()
            if abs_path not in seen_paths:
                files.append(file)
                seen_paths.add(abs_path)
    
    # Sort by name for consistent ordering
    return sorted(files, key=lambda p: p.name.lower())


def select_file() -> Optional[Path]:
    """Interactive file selection from uploads folder."""
    files = list_upload_files()
    
    if not files:
        print("\n[error] No video/audio files found in 'uploads/' directory")
        print("[info] Please place your video/audio files in the 'uploads/' folder")
        return None
    
    print("\n" + "="*60)
    print("SELECT VIDEO/AUDIO FILE")
    print("="*60)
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


def select_language():
    """Interactive language selection. Returns language code string."""
    print("\n" + "="*60)
    print("LANGUAGE SELECTION")
    print("="*60)
    print("\nOptions:")
    print("  [1] English only")
    print("  [2] Dutch only (Nederlands)")
    print("  [3] Multilingual: Dutch + English (auto-detect, supports code-switching)")
    print("  [4] Auto-detect language")
    print()
    
    while True:
        try:
            choice = input("Select language option: ").strip()
            
            if choice == "1":
                print("\n[selected] English only\n")
                return "en"
            
            if choice == "2":
                print("\n[selected] Dutch only (Nederlands)\n")
                return "nl"
            
            if choice == "3":
                print("\n[selected] Multilingual: Dutch + English (supports code-switching)\n")
                return "nl,en"  # Special code for multilingual
            
            if choice == "4":
                print("\n[selected] Auto-detect language\n")
                return "auto"  # Auto-detect
            
            print("[error] Please enter a number between 1 and 4")
        except KeyboardInterrupt:
            print("\n\n[info] Cancelled by user")
            return "en"  # Default to English


def select_speakers():
    """Interactive speaker selection. Returns tuple (enable_diar, num_speakers)."""
    print("\n" + "="*60)
    print("SPEAKER DIARIZATION")
    print("="*60)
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
                            print("[warning] More than 10 speakers may be slow. Continue? (y/n): ", end="")
                            if input().strip().lower() != 'y':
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


def calculate_emotion_percentages(data: dict) -> dict:
    """Calculate emotion percentages from transcript segments."""
    segments = data.get("segments", [])
    if not segments:
        return {}
    
    emotions = []
    for segment in segments:
        if isinstance(segment, dict) and "emotion" in segment:
            emotion = segment.get("emotion", "neutral")
            emotions.append(emotion)
    
    if not emotions:
        return {}
    
    # Count emotions
    emotion_counts = Counter(emotions)
    total = len(emotions)
    
    # Calculate percentages
    percentages = {}
    for emotion, count in emotion_counts.items():
        percentages[emotion] = (count / total) * 100
    
    # Sort by percentage (descending)
    sorted_percentages = dict(sorted(percentages.items(), key=lambda x: x[1], reverse=True))
    
    return sorted_percentages


def get_detected_speakers(data: dict) -> tuple:
    """Get number of detected speakers and their IDs from transcript segments."""
    segments = data.get("segments", [])
    if not segments:
        return 0, []
    
    speakers = set()
    for segment in segments:
        if isinstance(segment, dict) and "speaker" in segment:
            speaker = segment.get("speaker", "SPEAKER_00")
            speakers.add(speaker)
    
    speaker_list = sorted(speakers)
    num_speakers = len(speaker_list)
    
    return num_speakers, speaker_list


def summarize_transcript(json_path: Path):
    """Summarize a specific transcript JSON file."""
    print("\n" + "="*60)
    print("GENERATING SUMMARY")
    print("="*60 + "\n")
    
    # Load transcript
    data = load_json_transcript(json_path)
    if not data:
        print("[error] Could not load transcript")
        return False
    
    print(f"[file] Processing: {json_path.name}\n")
    
    # Extract text
    print("[extract] Extracting text from transcript...")
    text = extract_text_from_json(data)
    if not text:
        print("[error] No text found in transcript")
        return False
    
    print(f"[extract] ✓ Extracted {len(text)} characters\n")
    
    # Generate summary
    print("[summarize] Generating summary...")
    summary = summarize_text(text, max_length=150, min_length=80, use_rag=False)
    
    if not summary:
        print("[error] Could not generate summary")
        return False
    
    print(f"[summarize] ✓ Summary generated ({len(summary)} chars)\n")
    
    # Display summary
    print("="*60)
    print("SUMMARY:")
    print("="*60)
    print(summary)
    print("="*60 + "\n")
    
    # Save summaries
    txt_path, md_path = save_summaries(summary, json_path)
    
    # Create dashboard JSON (includes emotion detection)
    print("\n[emotion] Starting emotion detection and dashboard creation...")
    dashboard_path = create_dashboard_json(data, summary, json_path)
    
    if txt_path and md_path:
        print(f"\n[complete] ✓ Summary saved!")
        print(f"  TXT: {txt_path}")
        print(f"  MD:  {md_path}")
        if dashboard_path:
            print(f"  Dashboard JSON: {dashboard_path}\n")
        return True
    else:
        print("\n[error] Failed to save summaries\n")
        return False


def main():
    """Main interactive workflow."""
    print("\n" + "="*60)
    print("TRANSCRIPTION & SUMMARIZATION PIPELINE")
    print("="*60)
    print("\nThis script will:")
    print("  1. Select language (English, Dutch, or Multilingual)")
    print("  2. Transcribe your video/audio with speaker diarization")
    print("  3. Automatically generate a summary")
    print()
    
    # Step 1: Select file
    file_path = select_file()
    if not file_path:
        print("[error] No file selected. Exiting.")
        return
    
    # Step 2: Select language
    language = select_language()
    
    # Step 3: Select speakers
    enable_diar, num_speakers = select_speakers()
    
    # Step 4: Transcribe
    print("\n" + "="*60)
    print("TRANSCRIBING")
    print("="*60 + "\n")
    
    try:
        # Convert Path to string for process_item
        file_str = str(file_path) if isinstance(file_path, Path) else file_path
        
        # For auto-detect, we need to call transcribe_long_wav directly
        # because process_item only enables diarization if num_speakers is not None
        if enable_diar and num_speakers is None:
            # Auto-detect: need to call transcribe_long_wav directly
            from transcribe_files import (
                transcribe_long_wav, 
                to_wav_16k_mono, 
                enhance_audio,
                write_txt, write_json, write_srt, write_vtt, write_csv,
                OUT_DIR
            )
            import tempfile
            
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                p = Path(file_str).expanduser().resolve()
                
                # Extract audio if video
                if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
                    audio = tmp / (p.stem + ".mp3")
                    print(f"[extract] extracting audio from {p.name} -> {audio.name}")
                    import subprocess
                    cmd = ["ffmpeg", "-y", "-i", str(p), "-vn", "-acodec", "libmp3lame", "-q:a", "2", str(audio)]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
                
                # Transcribe with selected language and auto-detect speakers
                sentences = transcribe_long_wav(
                    wav,
                    lang=language,  # Use selected language
                    chunk_len=None,
                    overlap=5.0,
                    enable_diarization=True,  # Enable diarization
                    num_speakers=None  # Auto-detect
                )
                
                # Write output
                base = Path(stem)
                write_txt(base, sentences)
                write_json(base, sentences)
                write_srt(base, sentences)
                write_vtt(base, sentences)
                write_csv(base, sentences)  # CSV for manual checking
        else:
            # Fixed number or no diarization: use process_item
            # Note: process_item doesn't support language parameter yet, so we'll need to update it
            # For now, we'll use transcribe_long_wav for all cases to support language selection
            from transcribe_files import (
                transcribe_long_wav, 
                to_wav_16k_mono, 
                enhance_audio,
                write_txt, write_json, write_srt, write_vtt, write_csv,
                OUT_DIR
            )
            import tempfile
            
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                p = Path(file_str).expanduser().resolve()
                
                # Extract audio if video
                if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
                    audio = tmp / (p.stem + ".mp3")
                    print(f"[extract] extracting audio from {p.name} -> {audio.name}")
                    import subprocess
                    cmd = ["ffmpeg", "-y", "-i", str(p), "-vn", "-acodec", "libmp3lame", "-q:a", "2", str(audio)]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
                
                # Transcribe with selected language
                sentences = transcribe_long_wav(
                    wav,
                    lang=language,  # Use selected language
                    chunk_len=None,
                    overlap=5.0,
                    enable_diarization=enable_diar,
                    num_speakers=num_speakers
                )
                
                # Write output
                base = Path(stem)
                write_txt(base, sentences)
                write_json(base, sentences)
                write_srt(base, sentences)
                write_vtt(base, sentences)
                write_csv(base, sentences)  # CSV for manual checking
            
    except Exception as e:
        print(f"\n[error] Transcription failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 5: Find the generated transcript
    print("\n" + "="*60)
    print("FINDING TRANSCRIPT")
    print("="*60 + "\n")
    
    json_path = find_latest_json()
    if not json_path:
        print("[error] Could not find generated transcript")
        print("[info] Transcription may have failed")
        return
    
    print(f"[found] {json_path.name}\n")
    
    # Step 6: Summarize
    success = summarize_transcript(json_path)
    
    if success:
        # Load dashboard JSON to get emotion data and speaker info
        dashboard_path = DASHBOARD_DIR / f"{json_path.stem}_dashboard.json"
        emotion_percentages = {}
        num_speakers = 0
        speaker_list = []
        if dashboard_path.exists():
            try:
                dashboard_data = load_json_transcript(dashboard_path)
                transcript_data = dashboard_data.get("transcript", {})
                emotion_percentages = calculate_emotion_percentages(transcript_data)
                num_speakers, speaker_list = get_detected_speakers(transcript_data)
            except Exception as e:
                print(f"[warning] Could not load emotion/speaker data: {e}")
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETE!")
        print("="*60)
        print("\nOutput files:")
        print(f"  Transcript: {json_path}")
        print(f"  Summary TXT: {SUMMARIES_DIR / json_path.stem}_summary.txt")
        print(f"  Summary MD:  {SUMMARIES_DIR / json_path.stem}_summary.md")
        print(f"  Dashboard:   {DASHBOARD_DIR / json_path.stem}_dashboard.json")
        
        # Display emotion percentages
        if emotion_percentages:
            print("\nEmotion percentages:")
            for emotion, percentage in emotion_percentages.items():
                print(f"  {emotion.capitalize()}: {percentage:.1f}%")
        
        # Display detected speakers
        if num_speakers > 0:
            print(f"\nDetected speakers: {num_speakers}")
            print(f"  Speaker IDs: {', '.join(speaker_list)}")
        
        print()
    else:
        print("\n[warning] Transcription completed but summarization failed")
        print(f"[info] Transcript is available at: {json_path}\n")


if __name__ == "__main__":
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

