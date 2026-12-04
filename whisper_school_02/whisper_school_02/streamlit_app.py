#!/usr/bin/env python3
"""
Lightweight Streamlit UI for the transcription pipeline.
- Upload local audio/video (mp3/wav/m4a/flac/mp4/...) or paste a URL/YouTube link.
- Convert to 16 kHz mono + audio enhancement.
- VAD + optional diarization + transcription via the existing transcribe_files pipeline.
- Downloads: TXT, JSON, SRT, VTT generated in-memory.

Copyright (c) 2026 Jeremy van Gorp
Licensed under the MIT License. See LICENSE for details.
"""

import io
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st
import torch

# Hergebruik bestaande functies
from transcribe_files import (
    enhance_audio,
    to_wav_16k_mono,
    download_youtube_audio,
    transcribe_long_wav,
)


# ---------- helpers ----------
def _fmt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def sentences_to_txt(sentences: List[Dict]) -> str:
    lines = []
    for s in sentences:
        start = _fmt_ts(s.get("start", 0))
        text = s.get("text", "").strip()
        speaker = s.get("speaker", "SPEAKER_00")
        lines.append(f"[{start}] {speaker}: {text}")
    return "\n".join(lines)


def sentences_to_srt(sentences: List[Dict]) -> str:
    lines = []
    for idx, s in enumerate(sentences, 1):
        start = _fmt_ts(s.get("start", 0))
        end = _fmt_ts(s.get("end", 0))
        text = s.get("text", "").strip()
        speaker = s.get("speaker", "SPEAKER_00")
        lines.append(str(idx))
        lines.append(f"{start} --> {end}")
        lines.append(f"{speaker}: {text}" if speaker else text)
        lines.append("")  # empty line
    return "\n".join(lines)


def sentences_to_vtt(sentences: List[Dict]) -> str:
    lines = ["WEBVTT"]
    for s in sentences:
        start = _fmt_ts(s.get("start", 0)).replace(",", ".")
        end = _fmt_ts(s.get("end", 0)).replace(",", ".")
        text = s.get("text", "").strip()
        speaker = s.get("speaker", "SPEAKER_00")
        lines.append(f"{start} --> {end}")
        lines.append(f"{speaker}: {text}" if speaker else text)
        lines.append("")
    return "\n".join(lines)


def sentences_to_json(sentences: List[Dict]) -> str:
    return json.dumps(sentences, ensure_ascii=False, indent=2)


def prepare_downloads(sentences: List[Dict]) -> Dict[str, io.BytesIO]:
    return {
        "txt": io.BytesIO(sentences_to_txt(sentences).encode("utf-8")),
        "json": io.BytesIO(sentences_to_json(sentences).encode("utf-8")),
        "srt": io.BytesIO(sentences_to_srt(sentences).encode("utf-8")),
        "vtt": io.BytesIO(sentences_to_vtt(sentences).encode("utf-8")),
    }


# ---------- UI ----------
st.set_page_config(page_title="Whisper/Nemo Transcriber", layout="wide")
st.title("Transcribe with VAD + optional diarization")

st.markdown(
    """
Upload an audio/video file or paste a URL/YouTube link.
This uses the existing pipeline with VAD, word timestamps, and optional diarization.
"""
)

# Initialize session state for pause/stop controls
if "processing" not in st.session_state:
    st.session_state.processing = False
if "paused" not in st.session_state:
    st.session_state.paused = False
if "stopped" not in st.session_state:
    st.session_state.stopped = False

col_input, col_opts = st.columns([2, 1])

with col_input:
    uploaded = st.file_uploader(
        "Upload audio/video",
        type=["mp3", "wav", "m4a", "flac", "mp4", "mov", "mkv", "webm"],
    )
    url_input = st.text_input("Or URL/YouTube", placeholder="https://... (optional)")

with col_opts:
    st.markdown("**Language**")
    lang_options = {
        "English only": "en",
        "Dutch only": "nl",
        "Dutch + English (code-switch)": "nl,en",
        "Auto-detect": "auto",
    }
    lang_label = st.radio(
        "Choose transcription language",
        list(lang_options.keys()),
        index=0,
        help="Matches the CLI in transcribe_and_summarize: English, Dutch, bilingual (nl,en), or auto-detect.",
    )
    lang = lang_options[lang_label]

    st.markdown("**Speakers**")
    speaker_choice = st.selectbox(
        "Number of speakers",
        [
            "Single speaker (no diarization)",
            "2 speakers",
            "3 speakers",
            "4 speakers",
            "Custom...",
        ],
        index=0,
        help="Pick a fixed speaker count; choose 'Single speaker' to disable diarization.",
    )
    diarization_on = speaker_choice != "Single speaker (no diarization)"
    num_speakers: Optional[int] = None
    if diarization_on:
        if speaker_choice in {"2 speakers", "3 speakers", "4 speakers"}:
            num_speakers = int(speaker_choice.split()[0])
        else:
            num_speakers = st.number_input("Custom number of speakers", min_value=1, max_value=12, value=2, step=1)

    # Chunk size and overlap are auto-tuned in the pipeline; keep hidden for simplicity

# Control buttons - always visible and functional
st.markdown("---")
col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
with col_btn1:
    run_btn = st.button("Transcribe", type="primary", disabled=st.session_state.processing)
with col_btn2:
    stop_btn = st.button("Stop", type="secondary")
    if stop_btn:
        if st.session_state.processing:
            st.session_state.stopped = True
            st.session_state.processing = False
            st.session_state.paused = False
            st.warning("🛑 Stop requested. Processing will stop after the current step completes.")
            st.rerun()
        else:
            st.info("ℹ️ No processing active to stop.")
with col_btn3:
    if st.session_state.paused:
        resume_btn = st.button("Resume", type="secondary")
        if resume_btn:
            if st.session_state.processing:
                st.session_state.paused = False
                st.info("▶️ Resume requested. Processing will continue.")
                st.rerun()
            else:
                st.info("ℹ️ No processing to resume. Start a new transcription.")
    else:
        pause_btn = st.button("Pause", type="secondary")
        if pause_btn:
            if st.session_state.processing:
                st.session_state.paused = True
                st.info("⏸️ Pause requested. Processing will pause after the current step completes.")
                st.rerun()
            else:
                st.info("ℹ️ No processing active to pause.")

# Show status if processing
if st.session_state.processing:
    if st.session_state.stopped:
        st.error("🛑 Processing will be stopped after current step.")
    elif st.session_state.paused:
        st.warning("⏸️ Processing is paused. Click Resume to continue.")
    else:
        st.info("🔄 Processing in progress... Stop/Pause buttons work between steps (not during long transcription).")

if run_btn:
    if not uploaded and not url_input:
        st.warning("Upload a file or enter a URL.")
        st.stop()
    
    # Reset state and start processing
    st.session_state.stopped = False
    st.session_state.paused = False
    st.session_state.processing = True

    # Progress bar
    progress_bar = st.progress(0)
    progress_text = st.empty()
    
    with st.status("Processing...", expanded=True) as status:
        try:
            with tempfile.TemporaryDirectory() as td:
                tmpdir = Path(td)

                # 1) Acquire input (0-20%)
                if st.session_state.stopped:
                    st.warning("Processing stopped by user.")
                    st.session_state.processing = False
                    progress_bar.empty()
                    progress_text.empty()
                    st.stop()
                
                progress_bar.progress(5)
                progress_text.text("Preparing input... (5%)")
                
                if uploaded and url_input:
                    st.info("File upload detected; ignoring URL input.")
                if uploaded:
                    raw_path = tmpdir / uploaded.name
                    raw_path.write_bytes(uploaded.read())
                    stem = raw_path.stem
                    st.write(f"- Received file: {raw_path.name}")
                    source_path = raw_path
                    progress_bar.progress(15)
                    progress_text.text("File uploaded (15%)")
                else:
                    st.write(f"- Downloading from URL: {url_input}")
                    progress_bar.progress(10)
                    progress_text.text("Downloading from URL... (10%)")
                    source_path = download_youtube_audio(url_input.strip(), tmpdir)
                    stem = source_path.stem
                    st.write(f"- Downloaded audio: {source_path.name}")
                    progress_bar.progress(20)
                    progress_text.text("Download complete (20%)")

                # 2) Normalize + enhance (20-40%)
                if st.session_state.stopped:
                    st.warning("Processing stopped by user.")
                    st.session_state.processing = False
                    progress_bar.empty()
                    progress_text.empty()
                    st.stop()
                
                progress_bar.progress(25)
                progress_text.text("Converting audio format... (25%)")
                
                wav_temp = tmpdir / f"{stem}.temp.wav"
                wav_path = tmpdir / f"{stem}.16kmono.wav"
                st.write("- Converting to 16 kHz mono...")
                to_wav_16k_mono(source_path, wav_temp)
                progress_bar.progress(35)
                progress_text.text("Audio converted (35%)")
                
                st.write("- Enhancing audio...")
                enhance_audio(wav_temp, wav_path)
                progress_bar.progress(40)
                progress_text.text("Audio enhanced (40%)")

                # 3) Transcribe (40-90%)
                if st.session_state.stopped:
                    st.warning("Processing stopped by user.")
                    st.session_state.processing = False
                    progress_bar.empty()
                    progress_text.empty()
                    st.stop()
                
                if st.session_state.paused:
                    st.info("Processing paused. Click Resume to continue.")
                    # Keep processing state but pause execution
                    progress_bar.progress(40)
                    progress_text.text("Paused (40%)")
                    st.stop()
                
                progress_bar.progress(45)
                progress_text.text("Starting transcription... (45%)")
                
                st.write("- Transcribing with VAD and word timestamps...")
                st.write("⚠️ Note: Stop/Pause buttons work between steps. During transcription, the process cannot be interrupted.")
                
                # Check one more time before starting the long operation
                if st.session_state.stopped:
                    st.warning("Processing stopped by user before transcription.")
                    st.session_state.processing = False
                    progress_bar.empty()
                    progress_text.empty()
                    st.stop()
                
                # Note: transcribe_long_wav is blocking, so we can't update progress during it
                # We'll show a range and update to 90% when it completes
                sentences = transcribe_long_wav(
                    wav_path,
                    lang=lang,
                    chunk_len=None,   # auto-chunking inside pipeline
                    overlap=None,     # auto-overlap inside pipeline
                    enable_diarization=diarization_on,
                    num_speakers=num_speakers if diarization_on else None,
                )
                
                # Check if stopped during transcription (user clicked stop while transcription was running)
                if st.session_state.stopped:
                    st.warning("Processing was stopped. Partial results may be incomplete.")
                    st.session_state.processing = False
                    progress_bar.empty()
                    progress_text.empty()
                    st.stop()
                
                progress_bar.progress(90)
                progress_text.text("Transcription complete (90%)")

                if st.session_state.stopped:
                    st.warning("Processing stopped by user.")
                    st.session_state.processing = False
                    progress_bar.empty()
                    progress_text.empty()
                    st.stop()

                if not sentences:
                    st.error("No transcript generated.")
                    status.update(state="error")
                    st.session_state.processing = False
                    progress_bar.empty()
                    progress_text.empty()
                    st.stop()

                # 4) Finalizing (90-100%)
                progress_bar.progress(95)
                progress_text.text("Preparing results... (95%)")
                
                st.session_state.processing = False
                progress_bar.progress(100)
                progress_text.text("Complete! (100%)")
                
                st.success(f"Done! {len(sentences)} sentences.")
                status.update(state="complete", label="Transcription complete")

                # 4) Show results
                st.subheader("Transcript")
                for s in sentences:
                    start = _fmt_ts(s.get("start", 0))
                    speaker = s.get("speaker", "SPEAKER_00")
                    text = s.get("text", "")
                    st.markdown(f"**[{start}] {speaker}** {text}")

                # 5) Downloads
                downloads = prepare_downloads(sentences)
                st.subheader("Downloads")
                st.download_button("Download TXT", data=downloads["txt"], file_name=f"{stem}.txt")
                st.download_button("Download JSON", data=downloads["json"], file_name=f"{stem}.json")
                st.download_button("Download SRT", data=downloads["srt"], file_name=f"{stem}.srt")
                st.download_button("Download VTT", data=downloads["vtt"], file_name=f"{stem}.vtt")

        except Exception as e:
            st.session_state.processing = False
            progress_bar.empty()
            progress_text.empty()
            st.error(f"Error while processing: {e}")
            status.update(state="error", label="Error occurred")

