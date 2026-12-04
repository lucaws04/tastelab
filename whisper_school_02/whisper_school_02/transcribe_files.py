#!/usr/bin/env python3
# transcribe_files.py
#
# - Detect: file or URL (YouTube)
# - Download URL → audio-only (mp3) with yt-dlp
# - Convert to 16 kHz mono WAV (ffmpeg)
# - Transcribe using NVIDIA NeMo ASR (REQUIRED - no fallback)
# - Speaker Diarization using NVIDIA NeMo (optional)
# - Post-process: split sentences (., !, ?) + distribute timestamps
# - Export TXT (1 line per sentence + [hh:mm:ss.mmm]), JSON, SRT, VTT in ./transcripts
#
# REQUIREMENTS: nemo_toolkit[all] must be installed
#
# Copyright (c) 2026 Jeremy van Gorp
# Licensed under the MIT License. See LICENSE for details.

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['TORCH_USE_CUDA_DSA'] = '1'

import sys, subprocess, tempfile, json, re, math, time
import warnings
# Suppress deprecation warnings from external libraries (e.g., ctranslate2)
warnings.filterwarnings("ignore", category=UserWarning, module="ctranslate2")
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import Counter
import torch
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Whisper word extraction
try:
    from whisper_words import extract_whisper_words
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("[warn] whisper_words not available, will use NeMo word extraction (may fail)")

# Global punctuation model
PUNCT_MODEL = None

# Workaround for missing nv_one_logger dependency (internal NeMo dependency)
try:
    import nv_one_logger
except ImportError:
    import types
    import logging
    import sys

    # Root package
    nv_one_logger = types.ModuleType("nv_one_logger")
    nv_one_logger.__path__ = []  # mark as package

    # Subpackages
    api_module = types.ModuleType("nv_one_logger.api")
    api_module.__path__ = []

    config_module = types.ModuleType("nv_one_logger.api.config")

    training_telemetry_module = types.ModuleType("nv_one_logger.training_telemetry")
    training_telemetry_module.__path__ = []

    training_telemetry_api_module = types.ModuleType("nv_one_logger.training_telemetry.api")
    training_telemetry_api_module.__path__ = []

    callbacks_module = types.ModuleType("nv_one_logger.training_telemetry.api.callbacks")

    # NEW: config under nv_one_logger.training_telemetry.api
    training_telemetry_api_config_module = types.ModuleType(
        "nv_one_logger.training_telemetry.api.config"
    )
    
    # NEW: training_telemetry_provider module
    training_telemetry_provider_module = types.ModuleType(
        "nv_one_logger.training_telemetry.api.training_telemetry_provider"
    )
    
    # NEW: integration module
    training_telemetry_integration_module = types.ModuleType(
        "nv_one_logger.training_telemetry.integration"
    )
    training_telemetry_integration_module.__path__ = []
    
    # NEW: pytorch_lightning submodule in integration
    pytorch_lightning_integration_module = types.ModuleType(
        "nv_one_logger.training_telemetry.integration.pytorch_lightning"
    )

    # Mock classes NeMo might expect
    class OneLoggerConfig:
        def __init__(self, *args, **kwargs):
            pass

    class TrainingTelemetryConfig:
        def __init__(self, *args, **kwargs):
            pass
        
        def __getattr__(self, name):
            # Allow any attribute access to prevent AttributeError
            return None

    class TrainingTelemetry:
        def __init__(self, *args, **kwargs):
            pass
        def log(self, *args, **kwargs):
            pass
        def close(self, *args, **kwargs):
            pass

    class TrainingTelemetryAPI:
        def __init__(self, *args, **kwargs):
            pass
        def start_session(self, *args, **kwargs):
            pass
        def end_session(self, *args, **kwargs):
            pass
        def log_metric(self, *args, **kwargs):
            pass

    class TrainingTelemetryProvider:
        _instance = None
        
        def __init__(self, *args, **kwargs):
            pass
        
        @classmethod
        def instance(cls):
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance
        
        def with_base_config(self, *args, **kwargs):
            return self
        
        def with_export_config(self, *args, **kwargs):
            return self
        
        def configure_provider(self, *args, **kwargs):
            return self
        
        def __getattr__(self, name):
            # Return a callable that returns self for method chaining
            def chainable(*args, **kwargs):
                return self
            return chainable
    
    class TimeEventCallback:
        def __init__(self, *args, **kwargs):
            pass
        def __getattr__(self, name):
            return None

    # Expose classes on the right modules
    config_module.OneLoggerConfig = OneLoggerConfig
    training_telemetry_api_config_module.OneLoggerConfig = OneLoggerConfig
    training_telemetry_api_config_module.TrainingTelemetryConfig = TrainingTelemetryConfig
    training_telemetry_module.TrainingTelemetry = TrainingTelemetry
    training_telemetry_api_module.TrainingTelemetryAPI = TrainingTelemetryAPI

    # You can also expose a very simple callback base if NeMo references it
    class CallbackBase:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, *args, **kwargs):
            pass

    # Functions expected from nv_one_logger.training_telemetry.api.callbacks
    def on_app_start(*args, **kwargs):
        # NeMo expects a callable, return a no-op callback
        return CallbackBase(*args, **kwargs)

    # Optional extra no op functions, in case NeMo calls them
    def on_app_end(*args, **kwargs):
        return CallbackBase(*args, **kwargs)

    callbacks_module.CallbackBase = CallbackBase
    callbacks_module.on_app_start = on_app_start
    callbacks_module.on_app_end = on_app_end
    callbacks_module.__all__ = ["CallbackBase", "on_app_start", "on_app_end"]

    # Basic logger
    logger = logging.getLogger("nv_one_logger")
    logger.setLevel(logging.WARNING)
    nv_one_logger.logger = logger
    nv_one_logger.get_logger = lambda: logger

    # Wire modules together as attributes
    nv_one_logger.api = api_module
    nv_one_logger.training_telemetry = training_telemetry_module

    api_module.config = config_module

    training_telemetry_module.api = training_telemetry_api_module
    training_telemetry_api_module.callbacks = callbacks_module
    training_telemetry_api_module.config = training_telemetry_api_config_module
    training_telemetry_api_module.training_telemetry_provider = training_telemetry_provider_module
    training_telemetry_provider_module.TrainingTelemetryProvider = TrainingTelemetryProvider
    
    training_telemetry_module.integration = training_telemetry_integration_module
    training_telemetry_integration_module.pytorch_lightning = pytorch_lightning_integration_module
    pytorch_lightning_integration_module.TimeEventCallback = TimeEventCallback

    # Register everything in sys.modules so nested imports succeed
    sys.modules["nv_one_logger"] = nv_one_logger
    sys.modules["nv_one_logger.api"] = api_module
    sys.modules["nv_one_logger.api.config"] = config_module
    sys.modules["nv_one_logger.training_telemetry"] = training_telemetry_module
    sys.modules["nv_one_logger.training_telemetry.api"] = training_telemetry_api_module
    sys.modules["nv_one_logger.training_telemetry.api.callbacks"] = callbacks_module
    sys.modules["nv_one_logger.training_telemetry.api.config"] = training_telemetry_api_config_module
    sys.modules["nv_one_logger.training_telemetry.api.training_telemetry_provider"] = training_telemetry_provider_module
    sys.modules["nv_one_logger.training_telemetry.integration"] = training_telemetry_integration_module
    sys.modules["nv_one_logger.training_telemetry.integration.pytorch_lightning"] = pytorch_lightning_integration_module
    
    # Import hook to automatically create missing nv_one_logger submodules
    class NvOneLoggerImportHook:
        def find_spec(self, name, path, target=None):
            if name.startswith("nv_one_logger"):
                # Create a stub module for any missing nv_one_logger submodule
                if name not in sys.modules:
                    stub_module = types.ModuleType(name)
                    stub_module.__path__ = []
                    # Create a dummy class for any class access
                    class DummyClass:
                        def __init__(self, *args, **kwargs):
                            pass
                        def __getattr__(self, name):
                            return DummyClass()
                        def __call__(self, *args, **kwargs):
                            return DummyClass()
                    # Allow any attribute access
                    def stub_getattr(attr_name):
                        # Create nested submodules on demand
                        nested_name = f"{name}.{attr_name}"
                        if nested_name not in sys.modules:
                            nested_stub = types.ModuleType(nested_name)
                            nested_stub.__path__ = []
                            # Add dummy classes that NeMo might expect
                            for class_name in ["OneLoggerConfig", "TrainingTelemetryConfig", "TrainingTelemetry", "TrainingTelemetryAPI", "TrainingTelemetryProvider", "CallbackBase", "TimeEventCallback"]:
                                setattr(nested_stub, class_name, DummyClass)
                            sys.modules[nested_name] = nested_stub
                        return sys.modules.get(nested_name, DummyClass())
                    stub_module.__getattr__ = stub_getattr
                    # Add dummy classes at module level too
                    for class_name in ["OneLoggerConfig", "TrainingTelemetryConfig", "TrainingTelemetry", "TrainingTelemetryAPI", "TrainingTelemetryProvider", "CallbackBase", "TimeEventCallback"]:
                        setattr(stub_module, class_name, DummyClass)
                    sys.modules[name] = stub_module
                # Return None to let Python use the module we just created
                return None
            return None
    
    # Install the import hook
    if not any(isinstance(hook, NvOneLoggerImportHook) for hook in sys.meta_path):
        sys.meta_path.insert(0, NvOneLoggerImportHook())

    print("[info] Created comprehensive stub for missing nv_one_logger module with import hook")

# ---- model / export directory ----
OUT_DIR = Path("transcripts")
OUT_DIR.mkdir(exist_ok=True)

MANUAL_CHECK_DIR = Path("manual_check")
MANUAL_CHECK_DIR.mkdir(exist_ok=True)

# ===== GLOBAL MODELS (CACHING) =====
ASR_MODEL = None
ASR_DEVICE = None
SPEAKER_MODEL = None  # optional, for Titanet

# ===== HEURISTIC FLAGS - SAFE TO START WITH =====
# Preserve text
REMOVE_REPEATED_WORDS_ENABLED = True  # Enable to remove duplicate words/phrases

# Deduplication
SENTENCE_DEDUP_ENABLED = False          # in split_segments_into_sentences
CHUNK_DEDUP_ENABLED = False             # in transcribe_long_wav

SENTENCE_DEDUP_TIME_TOLERANCE = 0.05    # seconds
CHUNK_DEDUP_TIME_TOLERANCE = 0.05       # seconds

# Speaker heuristics - per word switching
MIN_NEW_SPK_WORDS = 1       # min number of words for stable new speaker (higher = more stable)
MIN_NEW_SPK_AVG_CONF = 0.4  # average confidence for new speaker (higher = more conservative)

MERGE_SAME_SPEAKER = False   # set to True later if desired
MERGE_MAX_GAP = 0.15         # only used if MERGE_SAME_SPEAKER = True

FIX_OVERLAP_ENABLED = True   # Overlap-fix enabled to prevent overlapping sentences

# Length restrictions - SHORTER for better readability
MAX_SENTENCE_DUR = 2.0      # seconds (reduced from 3.0)
MAX_SENTENCE_WORDS = 10     # (reduced from 15)

# VAD parameters - LESS AGGRESSIVE to preserve more dialogue
VAD_MIN_SILENCE_LEN = 0.3  # Shorter silence detection - preserve more speech (was 0.5)
VAD_SILENCE_THRESH = -35   # Slightly higher threshold - preserve more speech (was -40)

# Speaker window parameters - BETTER for speaker detection and separation
SPK_WINDOW_SIZE = 1.5     # Larger window = more context for better embedding quality
SPK_HOP_SIZE = 0.25       # Smaller hop = more samples = better speaker separation

# Chunking parameters - BALANCE between speed and accuracy + less missing dialogue
DEFAULT_CHUNK_LEN = 4.0   # Default chunk size (seconds) - slightly smaller for better context
MIN_CHUNK_LEN = 1.0       # Minimum chunk size for very short audio
CHUNK_OVERLAP = 1.5       # Overlap between chunks (seconds) - more overlap to avoid missing words

# Word-level segment parameters - SHORTER for shorter sentences
MAX_GAP_BETWEEN_WORDS = 0.3  # Max gap between words before new segment (reduced from 0.5)
MAX_SEGMENT_DURATION = 2.0   # Max segment duration in seconds (reduced from 3.0)
MAX_SEGMENT_WORDS = 8         # Max words per segment (reduced from 15)

# ---- helpers: time ----
def hms_ms(sec: float, srt=False) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if srt:
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))

def clean_text(text: str) -> str:
    """
    Remove unusual characters, emoji, and non-ASCII characters that don't belong in normal text.
    Preserves: letters, digits, punctuation, and basic whitespace.
    """
    if not text:
        return ""
    
    import re
    # Keep only: letters (including accented), digits, punctuation, and whitespace
    # Remove: emoji, unusual Unicode, control characters, etc.
    # Pattern: [a-zA-Z0-9\s.,!?;:'"()-] and accented characters (À-ÿ)
    cleaned = re.sub(r'[^\w\s.,!?;:\'"()\-À-ÿ]', '', text, flags=re.UNICODE)
    
    # Remove repeated whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned)
    
    # Remove strings that only contain unusual characters (like only ㅋㅋㅋ)
    if not re.search(r'[a-zA-ZÀ-ÿ]', cleaned):
        # If there are no normal letters, return empty
        return ""
    
    return cleaned.strip()

def restore_punctuation(text: str) -> str:
    """Add punctuation and capitalization to text using NeMo model"""
    global PUNCT_MODEL
    
    # Force CUDA usage for punctuation; fail fast if not available
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for punctuation model but not detected")
    
    if PUNCT_MODEL is None:
        try:
            from nemo.collections.nlp.models import PunctuationCapitalizationModel
            print("[punct] Loading punctuation model...")
            PUNCT_MODEL = PunctuationCapitalizationModel.from_pretrained(
                "punctuation_en_bert"
            )
            # Move to GPU explicitly
            PUNCT_MODEL = PUNCT_MODEL.to(torch.device("cuda"))
            print("[punct] Punctuation model loaded")
        except Exception as e:
            print(f"[punct] Failed to load punctuation model: {e}")
            print("[punct] Continuing without punctuation restoration")
            PUNCT_MODEL = "failed"  # Mark as failed to avoid retrying
            return text
    
    if PUNCT_MODEL == "failed" or not text.strip():
        return text
    
    try:
        # Model expects a list of sentences
        result = PUNCT_MODEL.add_punctuation_capitalization([text])
        return result[0]
    except Exception as e:
        print(f"[punct] Punctuation restoration failed: {e}")
        return text

def detect_speech_segments(wav_path: Path, min_silence_len: float = 0.5, silence_thresh: int = -40) -> List[Dict]:
    """
    Detect speech segments based on silences/pauses in the audio.
    Uses ffmpeg silencedetect filter to find natural utterance boundaries.
    """
    try:
        # Use ffmpeg silencedetect to find silences
        cmd = [
            "ffmpeg", "-i", str(wav_path), "-af", 
            f"silencedetect=noise={silence_thresh}dB:d={min_silence_len}",
            "-f", "null", "-"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        stderr_output = result.stderr
        
        # Parse silence start/end times from ffmpeg output
        silence_starts = []
        silence_ends = []
        
        for line in stderr_output.split('\n'):
            if 'silence_start:' in line:
                try:
                    start_time = float(line.split('silence_start: ')[1].split()[0])
                    silence_starts.append(start_time)
                except (IndexError, ValueError):
                    continue
            elif 'silence_end:' in line:
                try:
                    end_time = float(line.split('silence_end: ')[1].split()[0])
                    silence_ends.append(end_time)
                except (IndexError, ValueError):
                    continue
        
        # Convert silence intervals to speech segments
        total_duration = get_audio_duration(wav_path)
        if total_duration <= 0:
            return []
        
        speech_segments = []
        current_start = 0.0
        
        # Create speech segments between silences
        for i, silence_start in enumerate(silence_starts):
            if silence_start > current_start + 0.05:  # minimum 0.05s speech (less aggressive)
                speech_segments.append({
                    "start": current_start,
                    "end": silence_start,
                    "type": "speech"
                })
            
            # Next speech segment starts after this silence
            if i < len(silence_ends):
                current_start = silence_ends[i]
            else:
                current_start = silence_start + min_silence_len
        
        # Last segment to end of audio
        if current_start < total_duration - 0.05:  # Less aggressive
            speech_segments.append({
                "start": current_start,
                "end": total_duration,
                "type": "speech"
            })
        
        print(f"[vad] Detected {len(speech_segments)} speech segments from {total_duration:.1f}s audio")
        return speech_segments
        
    except Exception as e:
        print(f"[vad] VAD detection failed: {e}, falling back to full audio")
        total_duration = get_audio_duration(wav_path)
        return [{"start": 0.0, "end": total_duration, "type": "speech"}]


def get_audio_duration(wav_path: Path) -> float:
    """Get audio duration in seconds using ffprobe"""
    try:
        cmd = [
            "ffprobe", "-v", "quiet", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(wav_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError) as e:
        print(f"[warn] Could not get duration for {wav_path}: {e}")
        return 0.0

def make_audio_chunk(wav_path: Path, start_sec: float, end_sec: float, output_path: Path):
    """Extract audio chunk using ffmpeg"""
    duration = end_sec - start_sec
    cmd = [
        "ffmpeg", "-y", "-i", str(wav_path),
        "-ss", str(start_sec), "-t", str(duration),
        "-ac", "1", "-ar", "16000",  # Keep same format as main pipeline
        str(output_path)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def enforce_max_sentence_duration(
    sentences: List[Dict],
    max_dur: float = 3.0,
    max_words: int = 30,
) -> List[Dict]:
    """
    Ensure no sentence is longer than max_dur seconds or more than max_words words.
    Long sentences are split into smaller pieces at word boundaries with linear time distribution.
    Speaker label and confidence are preserved.
    """
    new_sentences: List[Dict] = []
    for s in sentences:
        start = float(s["start"])
        end = float(s["end"])
        text = s["text"]
        dur = max(0.0, end - start)
        speaker = s.get("speaker", "SPEAKER_00")
        speaker_conf = float(s.get("speaker_conf", 1.0))

        words = text.split()
        if not text.strip() or (dur <= max_dur and len(words) <= max_words):
            new_s = dict(s)
            new_s["speaker"] = speaker
            new_s["speaker_conf"] = speaker_conf
            new_sentences.append(new_s)
            continue

        if len(words) == 1:
            new_s = dict(s)
            new_s["speaker"] = speaker
            new_s["speaker_conf"] = speaker_conf
            new_sentences.append(new_s)
            continue

        n_parts_time = int(math.ceil(dur / max_dur))
        n_parts_words = int(math.ceil(len(words) / max_words))
        n_parts = max(1, max(n_parts_time, n_parts_words))

        words_per_part = max(1, len(words) // n_parts)

        t_cur = start
        t_step = dur / n_parts

        for i in range(n_parts):
            w_start = i * words_per_part
            if i == n_parts - 1:
                w_end = len(words)
            else:
                w_end = min(len(words), (i + 1) * words_per_part)

            part_words = words[w_start:w_end]
            if not part_words:
                continue

            part_text = " ".join(part_words).strip()
            sub_start = t_cur
            sub_end = min(end, t_cur + t_step)

            new_sentences.append({
                "start": sub_start,
                "end": sub_end,
                "text": part_text,
                "speaker": speaker,
                "speaker_conf": speaker_conf,
            })
            t_cur = sub_end

    return new_sentences


def fix_overlapping_sentences(sentences: List[Dict], min_dur: float = 0.15) -> List[Dict]:
    """
    Ensure there are no overlapping sentences:
    - if a new sentence starts before the end of the previous one
      then the end of the previous one is moved forward
    - guarantees that each SRT block comes nicely after each other
    """
    if not sentences:
        return sentences

    # sort by start time
    sentences = sorted(sentences, key=lambda s: (float(s["start"]), float(s["end"])))

    fixed: List[Dict] = [sentences[0]]

    for cur in sentences[1:]:
        prev = fixed[-1]

        prev_start = float(prev["start"])
        prev_end = float(prev["end"])
        cur_start = float(cur["start"])
        cur_end = float(cur["end"])

        # if the current sentence starts before the previous one ends
        if cur_start < prev_end:
            # cut the previous sentence at the start of the new one
            new_end = max(prev_start + min_dur, cur_start)
            if new_end > prev_start:
                prev["end"] = new_end
            else:
                # if it becomes really too short you can also choose to drop it
                # here we just keep it with min_dur
                prev["end"] = prev_start + min_dur

        fixed.append(cur)

    return fixed


def merge_consecutive_same_speaker(
    sentences: List[Dict],
    max_gap: float = 0.15
) -> List[Dict]:
    """
    Merge consecutive sentences from the same speaker that directly follow each other.
    This makes it a bit calmer per speaker without mixing speakers.
    """
    if not sentences:
        return sentences

    sentences = sorted(sentences, key=lambda s: (float(s["start"]), float(s["end"])))
    merged: List[Dict] = [sentences[0]]

    for cur in sentences[1:]:
        prev = merged[-1]

        same_speaker = prev.get("speaker", "SPEAKER_00") == cur.get("speaker", "SPEAKER_00")
        gap = float(cur["start"]) - float(prev["end"])

        if same_speaker and gap >= 0 and gap <= max_gap:
            # concatenate text
            prev["text"] = (prev["text"].rstrip() + " " + cur["text"].lstrip()).strip()
            # extend end time
            prev["end"] = cur["end"]
        else:
            merged.append(cur)

    return merged


def _dominant_speaker_for_interval(
    start_t: float,
    end_t: float,
    spk_windows: List[Dict],
) -> Tuple[str, float]:
    """
    Determine the dominant speaker in a small time interval
    based on overlapping spk_windows.
    Returns (speaker_label, confidence).
    """
    # Input validation
    if not spk_windows or not isinstance(spk_windows, list):
        return "SPEAKER_00", 0.0
    
    try:
        start_t = float(start_t)
        end_t = float(end_t)
    except (ValueError, TypeError):
        return "SPEAKER_00", 0.0
    
    # Validate time interval
    if end_t <= start_t or start_t < 0 or end_t < 0:
        return "SPEAKER_00", 0.0
    
    # Find overlapping windows with robust checks
    wins = []
    for w in spk_windows:
        if not isinstance(w, dict):
            continue
        try:
            w_start = float(w.get("start", 0))
            w_end = float(w.get("end", 0))
            # Check overlap
            if not (w_end <= start_t or w_start >= end_t):
                wins.append(w)
        except (ValueError, TypeError, KeyError):
            continue
    
    if not wins:
        return "SPEAKER_00", 0.0

    # Calculate weights with overlap
    weights = {}
    for w in wins:
        try:
            w_start = float(w.get("start", 0))
            w_end = float(w.get("end", 0))
            if w_end <= w_start:
                continue
            
            overlap = max(0.0, min(end_t, w_end) - max(start_t, w_start))
            if overlap <= 0.0:
                continue
            
            spk = str(w.get("speaker", "SPEAKER_00"))
            conf = float(w.get("speaker_conf", 1.0))
            conf = clip01(conf)  # Ensure confidence is valid
            
            weights[spk] = weights.get(spk, 0.0) + overlap * conf
        except (ValueError, TypeError, KeyError):
            continue

    if not weights:
        return "SPEAKER_00", 0.0

    try:
        best_spk, best_w = max(weights.items(), key=lambda kv: kv[1])
        total_w = sum(weights.values())
        conf = best_w / total_w if total_w > 0 else 1.0
        return best_spk, clip01(conf)
    except (ValueError, TypeError):
        return "SPEAKER_00", 0.0


def split_sentences_by_word_speaker(
    sentences: List[Dict],
    spk_windows: List[Dict],
    min_words_per_segment: int = 2,
    min_segment_dur: float = 0.3,
) -> List[Dict]:
    """
    Per sentence:
    - distribute time over words
    - determine speaker per word
    - create a new segment as soon as the speaker changes

    Short noise segments are attached as much as possible to previous text from the same speaker.
    """
    # Input validation
    if not sentences or not isinstance(sentences, list):
        return []
    
    if not spk_windows or not isinstance(spk_windows, list):
        # Fallback: assign default speaker
        result = []
        for s in sentences:
            if not isinstance(s, dict):
                continue
            s_out = dict(s)
            s_out.setdefault("speaker", "SPEAKER_00")
            s_out.setdefault("speaker_conf", 1.0)
            result.append(s_out)
        return result

    # Sort windows with error handling
    try:
        spk_windows = sorted(spk_windows, key=lambda w: float(w.get("start", 0)) if isinstance(w, dict) else 0)
    except (ValueError, TypeError, KeyError):
        # Fallback if sorting fails
        spk_windows = [w for w in spk_windows if isinstance(w, dict)]
    
    new_sentences: List[Dict] = []

    for s in sentences:
        if not isinstance(s, dict):
            continue
        
        try:
            # Extract and validate data
            start = float(s.get("start", 0))
            end = float(s.get("end", 0))
            text = str(s.get("text", "")).strip()
            
            # Skip invalid entries
            if not text or end <= start or start < 0 or end < 0:
                continue

            words = text.split()
            if not words:
                continue
            
            # Handle single word or invalid duration
            if len(words) == 1 or (end - start) < 0.01:
                spk, conf = _dominant_speaker_for_interval(start, end, spk_windows)
                s_out = dict(s)
                s_out["start"] = start
                s_out["end"] = end
                s_out["text"] = text
                s_out["speaker"] = spk
                s_out["speaker_conf"] = conf
                new_sentences.append(s_out)
                continue

            dur = end - start
            if dur <= 0:
                continue
            
            t_per_word = dur / len(words)
            if t_per_word <= 0:
                continue

            # step 1: determine speaker per word
            word_infos = []
            for i, w in enumerate(words):
                if not w or not w.strip():
                    continue
                w_start = start + i * t_per_word
                w_end = start + (i + 1) * t_per_word
                # Ensure w_end doesn't exceed end
                if i == len(words) - 1:
                    w_end = end
                
                spk, conf = _dominant_speaker_for_interval(w_start, w_end, spk_windows)
                word_infos.append({
                    "text": w.strip(),
                    "start": w_start,
                    "end": w_end,
                    "speaker": spk,
                    "conf": conf,
                })
            
            if not word_infos:
                continue

            # step 2: merge words into segments per speaker
            cur_words = []
            cur_start = None
            cur_end = None
            cur_spk = None
            cur_conf_acc = 0.0
            cur_conf_count = 0

            def flush_segment():
                nonlocal cur_words, cur_start, cur_end, cur_spk, cur_conf_acc, cur_conf_count
                if not cur_words or cur_start is None or cur_end is None:
                    return
                
                seg_text = " ".join(cur_words).strip()
                if not seg_text:
                    cur_words = []
                    cur_start = None
                    cur_end = None
                    cur_spk = None
                    cur_conf_acc = 0.0
                    cur_conf_count = 0
                    return

                # Validate duration
                seg_dur = cur_end - cur_start
                if seg_dur <= 0:
                    cur_words = []
                    cur_start = None
                    cur_end = None
                    cur_spk = None
                    cur_conf_acc = 0.0
                    cur_conf_count = 0
                    return
                
                if (
                    len(cur_words) < min_words_per_segment
                    and seg_dur < min_segment_dur
                    and new_sentences
                    and cur_spk is not None
                ):
                    prev = new_sentences[-1]
                    if (
                        prev.get("speaker") == cur_spk
                        and float(cur_start) >= float(prev.get("start", 0))
                    ):
                        prev["text"] = (prev["text"].rstrip() + " " + seg_text).strip()
                        prev["end"] = cur_end
                        cur_words = []
                        cur_start = None
                        cur_end = None
                        cur_spk = None
                        cur_conf_acc = 0.0
                        cur_conf_count = 0
                        return

                # Create new segment
                avg_conf = cur_conf_acc / cur_conf_count if cur_conf_count > 0 else 1.0
                new_sentences.append({
                    "start": cur_start,
                    "end": cur_end,
                    "text": seg_text,
                    "speaker": cur_spk or "SPEAKER_00",
                    "speaker_conf": clip01(avg_conf),
                })
                cur_words = []
                cur_start = None
                cur_end = None
                cur_spk = None
                cur_conf_acc = 0.0
                cur_conf_count = 0

            pending_new = []  # buffer for possible new speaker
            
            for wi in word_infos:
                if not isinstance(wi, dict):
                    continue
                
                w_spk = wi.get("speaker", "SPEAKER_00")
                w_text = str(wi.get("text", "")).strip()
                w_start = float(wi.get("start", 0))
                w_end = float(wi.get("end", 0))
                w_conf = float(wi.get("conf", 1.0))
                
                if not w_text or w_end <= w_start:
                    continue
                
                if cur_spk is None:
                    cur_spk = w_spk
                    cur_start = w_start
                    cur_end = w_end
                    cur_words = [w_text]
                    cur_conf_acc = w_conf
                    cur_conf_count = 1
                    pending_new = []
                    continue

                if w_spk == cur_spk:
                    # Confirm running speaker, flush any pending_new to current segment
                    if pending_new:
                        for pw in pending_new:
                            cur_words.append(pw["text"])
                            cur_end = pw["end"]
                            cur_conf_acc += pw["conf"]
                            cur_conf_count += 1
                        pending_new = []
                    
                    cur_words.append(w_text)
                    cur_end = w_end
                    cur_conf_acc += w_conf
                    cur_conf_count += 1
                else:
                    # New speaker, buffer first
                    pending_new.append({
                        "text": w_text,
                        "start": w_start,
                        "end": w_end,
                        "speaker": w_spk,
                        "conf": w_conf,
                    })
                    
                    if len(pending_new) >= MIN_NEW_SPK_WORDS:
                        avg_conf = sum(p["conf"] for p in pending_new) / len(pending_new)
                        
                        if avg_conf >= MIN_NEW_SPK_AVG_CONF:
                            # Real switch
                            flush_segment()
                            new_first = pending_new[0]
                            cur_spk = new_first["speaker"]
                            cur_start = new_first["start"]
                            cur_end = pending_new[-1]["end"]
                            cur_words = [p["text"] for p in pending_new]
                            cur_conf_acc = sum(p["conf"] for p in pending_new)
                            cur_conf_count = len(pending_new)
                            pending_new = []
                    # If not enough words or too low confidence, keep buffering

            # Flush any pending_new at the end
            if pending_new:
                # If we're at the end and there are still pending words, add them to current segment
                # or create a new segment if there are enough
                if len(pending_new) >= MIN_NEW_SPK_WORDS:
                    avg_conf = sum(p["conf"] for p in pending_new) / len(pending_new)
                    if avg_conf >= MIN_NEW_SPK_AVG_CONF:
                        flush_segment()
                        new_first = pending_new[0]
                        cur_spk = new_first["speaker"]
                        cur_start = new_first["start"]
                        cur_end = pending_new[-1]["end"]
                        cur_words = [p["text"] for p in pending_new]
                        cur_conf_acc = sum(p["conf"] for p in pending_new)
                        cur_conf_count = len(pending_new)
                    else:
                        # Too low confidence, add to current segment
                        for pw in pending_new:
                            cur_words.append(pw["text"])
                            cur_end = pw["end"]
                            cur_conf_acc += pw["conf"]
                            cur_conf_count += 1
                else:
                    # Too few words, add to current segment
                    for pw in pending_new:
                        cur_words.append(pw["text"])
                        cur_end = pw["end"]
                        cur_conf_acc += pw["conf"]
                        cur_conf_count += 1
            
            flush_segment()
            
        except (ValueError, TypeError, KeyError) as e:
            # Skip problematic sentences but continue processing
            print(f"[warn] Skipping sentence due to error: {e}")
            continue

    return new_sentences


def compute_window_speakers(
    wav_path: Path,
    num_speakers: Optional[int] = None,
    window_size: float = 0.3,
    hop_size: float = 0.1,
    max_auto_speakers: int = 6,
    min_silhouette_gain: float = 0.005,
) -> List[Dict]:
    """
    Create Titanet embeddings on sliding windows over the entire audio
    Cluster those embeddings to speakers
    Returns a list of windows: {start, end, speaker, speaker_conf}
    """
    try:
        spk_model = get_speaker_model()
    except ImportError as e:
        print(f"[spk] Could not import EncDecSpeakerLabelModel: {e}")
        return []
    except Exception as e:
        print(f"[spk] Could not load speaker model: {e}")
        return []

    dur = get_audio_duration(wav_path)
    if dur <= 0:
        print("[spk] Cannot compute window speakers, invalid duration")
        return []

    print(f"[spk] Computing window speakers on audio of {dur:.1f}s")

    embeddings = []
    win_times = []

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        t = 0.0
        idx = 0
        while t < dur:
            start = t
            end = min(dur, t + window_size)
            if end <= start + 0.05:
                break

            chunk_file = tmpdir / f"win_{idx:05d}.wav"
            try:
                make_audio_chunk(wav_path, start, end, chunk_file)
                embs = spk_model.get_embedding(str(chunk_file))
                emb_vec = embs.squeeze().detach().cpu().numpy()
                embeddings.append(emb_vec)
                win_times.append((start, end))
                idx += 1
            except Exception as ex:
                print(f"[spk] Failed window {start:.2f}-{end:.2f}: {ex}")
            t += hop_size

    if not embeddings:
        print("[spk] No window embeddings extracted")
        return []

    X = np.stack(embeddings, axis=0)
    mask_finite = np.isfinite(X).all(axis=1)
    if not mask_finite.any():
        print("[spk] All window embeddings contain NaN or inf")
        return []

    X_clean = X[mask_finite]
    clean_times = [t for keep, t in zip(mask_finite, win_times) if keep]

    if len(X_clean) == 0:
        print("[spk] No valid window embeddings after NaN filtering")
        return []

    # determine number of speakers
    if num_speakers is None:
        # Limit max speakers to 6 for better accuracy (most conversations have 2-4 speakers)
        max_k = min(min(max_auto_speakers, 6), len(X_clean))
        best_k = 2  # Default to 2 speakers (most common case)
        best_score = -1.0
        scores_by_k = {}
        print(f"[spk] Auto selecting speakers up to k={max_k}")
        for k in range(2, max_k + 1):
            try:
                # Better KMeans for evaluation - more initializations for better clustering
                km = KMeans(n_clusters=k, random_state=42, n_init=100, max_iter=500, tol=1e-5)  # Increased from 50
                labels_tmp = km.fit_predict(X_clean)
                score = silhouette_score(X_clean, labels_tmp)
                scores_by_k[k] = score
                print(f"[spk] k={k} silhouette={score:.4f}")
                
                # Use Elbow method: choose k with best score, but require at least 0.003 improvement
                # Lower threshold to be less strict and better detect 2 speakers
                if score > best_score + 0.003:
                    best_score = score
                    best_k = k
                # If score is significantly worse, stop early (Elbow point)
                elif score < best_score - 0.01:
                    print(f"[spk] Score decreased significantly, stopping at k={best_k}")
                    break
            except Exception as ex:
                print(f"[spk] k={k} failed: {ex}")
                continue
        
        # Fallback: if best_k is still default and we have scores, use the best one
        # This handles cases where threshold wasn't met but we still want the best k
        if best_score < 0 and scores_by_k:
            best_k = max(scores_by_k.items(), key=lambda x: x[1])[0]
            best_score = scores_by_k[best_k]
            print(f"[spk] Using best k={best_k} from all tested values")
        
        # Additional check: if we have very few embeddings, limit to reasonable number
        if len(X_clean) < 20 and best_k > 3:
            print(f"[spk] Limited to k=3 due to few embeddings ({len(X_clean)})")
            best_k = min(3, best_k)
        
        # Ensure at least 2 speakers if we have enough data
        if len(X_clean) >= 10 and best_k < 2:
            print(f"[spk] Ensuring minimum k=2 (have {len(X_clean)} embeddings)")
            best_k = 2
        
        k = best_k
        print(f"[spk] Auto selected k={k} with silhouette={best_score:.4f}")
    else:
        k = min(num_speakers, len(X_clean))
        print(f"[spk] Using fixed speakers k={k}")
    
    print(f"[spk] Clustering for {k} speaker(s)...")

    if k < 1:
        return []

    try:
        # Better KMeans configuration for better speaker separation
        km = KMeans(n_clusters=k, random_state=42, n_init=100, max_iter=1000, tol=1e-6)
        labels = km.fit_predict(X_clean)
        
        # ALWAYS normalize labels to ensure they start at 0 and are consecutive (0, 1, 2, ...)
        # This is critical: KMeans can give labels like [0, 1, 2] or [1, 2, 3] or [0, 2, 3]
        # We always want [0, 1, 2] starting from 0
        unique_labels = sorted(set(labels))
        label_normalization_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
        labels = np.array([label_normalization_map[int(lab)] for lab in labels])
        k = len(unique_labels)  # Update k to actual number of unique labels
        print(f"[spk] Normalized labels to start at 0: {len(unique_labels)} clusters (0-{k-1})")
        
        # Check for empty or very small clusters
        from collections import Counter
        cluster_sizes = Counter(labels)
        print(f"[spk] Initial cluster sizes: {dict(cluster_sizes)}")
        
        # Only apply aggressive cluster size filtering for auto-detect mode
        # When num_speakers is explicitly set, respect the user's choice and don't remove clusters
        if num_speakers is None:
            # Auto-detect mode: can remove small clusters if they're likely noise
            # Less aggressive threshold: a cluster should be at least 3% of total, or at least 3 samples
            min_cluster_size = max(3, int(len(X_clean) * 0.03))  # At least 3% of total or 3 samples
            
            # Also check if any cluster is significantly smaller than others (less than 5% of largest)
            if cluster_sizes:
                max_cluster_size = max(cluster_sizes.values())
                min_relative_size = max(3, int(max_cluster_size * 0.05))  # At least 5% of largest cluster
                min_cluster_size = max(min_cluster_size, min_relative_size)
            
            print(f"[spk] Auto-detect mode: checking clusters with min_size={min_cluster_size}")
            
            # Find clusters that are too small (likely empty or noise)
            valid_clusters = {c: size for c, size in cluster_sizes.items() if size >= min_cluster_size}
            
            # If we have fewer valid clusters than requested, merge small clusters
            if len(valid_clusters) < k:
                removed_count = k - len(valid_clusters)
                print(f"[spk] Detected {removed_count} empty/small cluster(s) (requested k={k}, actual speakers={len(valid_clusters)})")
                
                if len(valid_clusters) > 0:
                    # Remap labels: assign small clusters to nearest valid cluster
                    cluster_centers = km.cluster_centers_
                    valid_cluster_ids = sorted(valid_clusters.keys())
                    
                    # Create mapping: old_label -> new_label
                    label_map = {}
                    new_label = 0
                    for old_label in range(k):
                        if old_label in valid_clusters:
                            label_map[old_label] = new_label
                            new_label += 1
                        else:
                            # Find nearest valid cluster center
                            if len(valid_cluster_ids) > 0:
                                distances_to_valid = [np.linalg.norm(cluster_centers[old_label] - cluster_centers[vc]) 
                                                     for vc in valid_cluster_ids]
                                nearest_valid = valid_cluster_ids[np.argmin(distances_to_valid)]
                                label_map[old_label] = label_map[nearest_valid]
                            else:
                                label_map[old_label] = 0
                    
                    # Remap all labels
                    labels = np.array([label_map[int(lab)] for lab in labels])
                    k = len(valid_clusters)
                    
                    # Recalculate distances with new cluster count
                    # Re-cluster with correct k to get proper distances
                    if k > 0:
                        km = KMeans(n_clusters=k, random_state=42, n_init=100, max_iter=1000, tol=1e-6)
                        labels = km.fit_predict(X_clean)
                        # ALWAYS normalize after re-clustering
                        unique_labels = sorted(set(labels))
                        label_normalization_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
                        labels = np.array([label_normalization_map[int(lab)] for lab in labels])
                        k = len(unique_labels)
                        print(f"[spk] Adjusted to k={k} actual speakers (normalized to 0-{k-1})")
                else:
                    print(f"[spk] Warning: No valid clusters found, using k=1")
                    k = 1
                    labels = np.zeros(len(X_clean), dtype=int)
        else:
            # Explicit num_speakers mode: respect user's choice, don't remove clusters
            # Only check for completely empty clusters (size 0)
            print(f"[spk] Explicit speaker count mode: respecting requested k={k} speakers")
            empty_clusters = {c: size for c, size in cluster_sizes.items() if size == 0}
            if empty_clusters:
                print(f"[spk] Warning: Found {len(empty_clusters)} empty cluster(s), re-clustering to ensure k={k}")
                # Re-cluster to ensure all clusters have at least some points
                km = KMeans(
                    n_clusters=k, 
                    random_state=42, 
                    n_init=100, 
                    max_iter=1000, 
                    tol=1e-6
                )
                labels = km.fit_predict(X_clean)
                # Re-normalize after re-clustering
                unique_labels = sorted(set(labels))
                label_normalization_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
                labels = np.array([label_normalization_map[int(lab)] for lab in labels])
                k = len(unique_labels)
                print(f"[spk] Re-clustered to ensure k={k} non-empty clusters")
        
        # Final normalization: ALWAYS ensure labels start at 0 and are consecutive (0, 1, 2, ...)
        unique_labels = sorted(set(labels))
        label_normalization_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
        labels = np.array([label_normalization_map[int(lab)] for lab in labels])
        k = len(unique_labels)
        print(f"[spk] Final normalization: speaker labels now 0-{k-1} (SPEAKER_00 to SPEAKER_{k-1:02d})")
        
        # Normalize labels to always start at 0 and be consecutive (0, 1, 2, ...)
        # This ensures SPEAKER_00, SPEAKER_01, SPEAKER_02 even if KMeans gave 0, 2, 3
        unique_labels = sorted(set(labels))
        label_normalization_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
        labels = np.array([label_normalization_map[int(lab)] for lab in labels])
        k = len(unique_labels)  # Update k to actual number of unique labels
        print(f"[spk] Normalized speaker labels to 0-{k-1} (SPEAKER_00 to SPEAKER_{k-1:02d})")

        # distance to all clusters for softmax confidence
        distances = km.transform(X_clean)  # shape (n_samples, k)
    except Exception as e:
        print(f"[spk] KMeans clustering failed: {e}")
        return []

    segments = []
    try:
        for (start, end), lab, dist_row in zip(clean_times, labels, distances):
            try:
                # Validate inputs
                start = float(start)
                end = float(end)
                if end <= start or start < 0:
                    continue
                
                lab = int(lab)
                if lab < 0 or lab >= k:
                    continue
                
                # softmax over -distance with error handling
                try:
                    row = -dist_row
                    if not np.isfinite(row).all():
                        continue
                    row = row - row.max()
                    exps = np.exp(row)
                    exps_sum = exps.sum()
                    if exps_sum <= 0 or not np.isfinite(exps_sum):
                        continue
                    probs = exps / exps_sum
                    conf = float(probs[lab])
                    conf = clip01(conf)
                except (ValueError, TypeError, OverflowError):
                    conf = 0.5  # Default confidence on error

                segments.append({
                    "start": start,
                    "end": end,
                    "speaker": f"SPEAKER_{lab:02d}",
                    "speaker_conf": conf,
                })
            except (ValueError, TypeError, KeyError):
                continue
    except Exception as e:
        print(f"[spk] Error processing segments: {e}")
        return []

    if not segments:
        print("[spk] No valid segments created")
        return []

    try:
        uniq = sorted(set(s["speaker"] for s in segments))
        num_speakers = len(uniq)
        print(f"[spk] ✓ Detected {num_speakers} speaker(s): {uniq}")
        print(f"[spk] Total windows: {len(segments)}")
    except Exception as e:
        print(f"[spk] Error summarizing speakers: {e}")
    
    return segments


def extract_words_with_timestamps(wav: Path) -> List[Dict]:
    """
    Robust fallback:
    - If NeMo gives no word timestamps → return [] so the caller falls back.
    - Never break transcription if timestamps unsupported.
    """
    try:
        asr_model, device = get_asr_model()
    except Exception:
        return []
    
    try:
        hyps = asr_model.transcribe(
            [str(wav)],
            return_hypotheses=True,
            batch_size=1,
            num_workers=0,
        )
    except Exception:
        return []
    
    if not hyps or not hasattr(hyps[0], "words"):
        return []
    
    words_raw = hyps[0].words
    if not words_raw:
        # Return empty list so caller falls back to non-word transcription
        return []
    
    words_out = []
    for w in words_raw:
        try:
            text = getattr(w, "word", "").strip()
            start = float(getattr(w, "start", None))
            end = float(getattr(w, "end", None))
            
            if not text or start is None or end is None:
                continue
            
            if end <= start:
                continue
            
            words_out.append({"text": text, "start": start, "end": end})
        except Exception:
            continue
    
    print(f"[words] Extracted {len(words_out)} words from {wav.name}")
    return words_out


def apply_viterbi_smoothing(
    words_with_speaker: List[Dict],
    transition_penalty: float = 0.3,
    min_confidence_threshold: float = 0.5,
) -> List[Dict]:
    """
    Apply Viterbi-style smoothing with speaker transition penalties.
    
    This algorithm prefers speaker continuity by penalizing speaker switches,
    especially for words with low confidence. It uses dynamic programming
    to find the most likely sequence of speakers given the observations.
    
    Args:
        words_with_speaker: List of word dicts with 'speaker', 'speaker_conf', 'start', 'end'
        transition_penalty: Penalty for switching speakers (0.0-1.0, higher = more penalty)
        min_confidence_threshold: Words below this confidence get higher transition penalty
    
    Returns:
        List of word dicts with improved speaker labels using Viterbi alignment
    """
    if not words_with_speaker or len(words_with_speaker) < 2:
        return words_with_speaker
    
    # Sort by time
    words_sorted = sorted(words_with_speaker, key=lambda w: float(w.get("start", 0)))
    
    # Get all unique speakers
    all_speakers = sorted(set(w.get("speaker", "SPEAKER_00") for w in words_sorted))
    num_speakers = len(all_speakers)
    
    if num_speakers < 2:
        return words_sorted
    
    # Build speaker index map
    speaker_to_idx = {spk: i for i, spk in enumerate(all_speakers)}
    idx_to_speaker = {i: spk for spk, i in speaker_to_idx.items()}
    
    n = len(words_sorted)
    
    # Initialize DP table: dp[i][s] = best score for ending at word i with speaker s
    dp = [[float('-inf')] * num_speakers for _ in range(n)]
    backpointer = [[-1] * num_speakers for _ in range(n)]
    
    # Initial state: first word can be any speaker with its observation probability
    first_word = words_sorted[0]
    first_speaker = first_word.get("speaker", "SPEAKER_00")
    first_conf = float(first_word.get("speaker_conf", 0.5))
    
    for s_idx in range(num_speakers):
        if s_idx == speaker_to_idx.get(first_speaker, 0):
            # Prefer the original speaker with its confidence
            dp[0][s_idx] = first_conf
        else:
            # Other speakers less likely
            dp[0][s_idx] = (1.0 - first_conf) / (num_speakers - 1)
        backpointer[0][s_idx] = -1
    
    # Fill DP table
    for i in range(1, n):
        word = words_sorted[i]
        obs_speaker = word.get("speaker", "SPEAKER_00")
        obs_conf = float(word.get("speaker_conf", 0.5))
        
        # Get transition penalty - higher for low confidence words
        current_transition_penalty = transition_penalty
        if obs_conf < min_confidence_threshold:
            current_transition_penalty = min(0.7, transition_penalty * (2.0 - obs_conf))
        
        for s_curr in range(num_speakers):
            best_score = float('-inf')
            best_prev = -1
            
            # Observation probability: how likely is this speaker given the observation
            if s_curr == speaker_to_idx.get(obs_speaker, 0):
                obs_prob = obs_conf  # High probability if matches observation
            else:
                obs_prob = (1.0 - obs_conf) / max(1, num_speakers - 1)
            
            for s_prev in range(num_speakers):
                prev_score = dp[i-1][s_prev]
                
                # Transition probability
                if s_curr == s_prev:
                    # Same speaker: no penalty (continuity is good)
                    transition_prob = 1.0
                else:
                    # Different speaker: apply penalty (prefer continuity)
                    transition_prob = current_transition_penalty
                
                score = prev_score + np.log(max(1e-10, transition_prob)) + np.log(max(1e-10, obs_prob))
                
                if score > best_score:
                    best_score = score
                    best_prev = s_prev
            
            dp[i][s_curr] = best_score
            backpointer[i][s_curr] = best_prev
    
    # Backtrack to find best path
    best_final_idx = max(range(num_speakers), key=lambda s: dp[n-1][s])
    
    # Reconstruct path
    path = [None] * n
    path[n-1] = best_final_idx
    
    for i in range(n-2, -1, -1):
        path[i] = backpointer[i+1][path[i+1]]
    
    # Apply path to words
    smoothed = [dict(w) for w in words_sorted]
    corrections = 0
    
    for i, speaker_idx in enumerate(path):
        new_speaker = idx_to_speaker[speaker_idx]
        old_speaker = smoothed[i].get("speaker", "SPEAKER_00")
        
        if new_speaker != old_speaker:
            smoothed[i]["speaker"] = new_speaker
            # Adjust confidence: if we changed speaker, slightly reduce confidence
            old_conf = float(smoothed[i].get("speaker_conf", 0.5))
            smoothed[i]["speaker_conf"] = max(0.3, old_conf * 0.9)
            corrections += 1
    
    if corrections > 0:
        print(f"[viterbi] Applied Viterbi smoothing: corrected {corrections}/{n} words ({100*corrections/n:.1f}%)")
    
    return smoothed


def apply_temporal_smoothing(
    words_with_speaker: List[Dict],
    window_size: float = 0.8,
    min_confidence: float = 0.4,
) -> List[Dict]:
    """
    Apply temporal smoothing to improve speaker detection accuracy.
    
    This function corrects speaker labels by considering temporal continuity:
    - Words with low confidence are corrected based on nearby high-confidence words
    - Words within a time window are more likely to have the same speaker
    - Reduces errors from isolated misclassifications
    
    Args:
        words_with_speaker: List of word dicts with 'speaker', 'speaker_conf', 'start', 'end'
        window_size: Time window in seconds to consider for smoothing (default: 0.8s)
        min_confidence: Minimum confidence threshold for correction (default: 0.4)
    
    Returns:
        List of word dicts with improved speaker labels
    """
    if not words_with_speaker or len(words_with_speaker) < 2:
        return words_with_speaker
    
    # Create a copy to avoid modifying original
    smoothed = [dict(w) for w in words_with_speaker]
    
    # Track how many corrections we make
    corrections = 0
    
    for i, word in enumerate(smoothed):
        start = float(word.get("start", 0.0))
        end = float(word.get("end", start + 0.2))
        word_mid = (start + end) / 2.0
        current_speaker = word.get("speaker", "SPEAKER_00")
        current_conf = float(word.get("speaker_conf", 0.0))
        
        # Only correct words with low confidence
        if current_conf >= min_confidence:
            continue
        
        # Find nearby words within the time window
        nearby_words = []
        for j, other_word in enumerate(smoothed):
            if i == j:
                continue
            
            other_start = float(other_word.get("start", 0.0))
            other_end = float(other_word.get("end", other_start + 0.2))
            other_mid = (other_start + other_end) / 2.0
            
            # Check if within time window
            time_diff = abs(other_mid - word_mid)
            if time_diff <= window_size:
                other_speaker = other_word.get("speaker", "SPEAKER_00")
                other_conf = float(other_word.get("speaker_conf", 0.0))
                nearby_words.append({
                    "index": j,
                    "speaker": other_speaker,
                    "confidence": other_conf,
                    "time_diff": time_diff
                })
        
        if not nearby_words:
            continue
        
        # Count speakers in nearby words, weighted by confidence and proximity
        speaker_scores = {}
        for nearby in nearby_words:
            spk = nearby["speaker"]
            conf = nearby["confidence"]
            time_diff = nearby["time_diff"]
            
            # Weight: higher confidence and closer in time = higher weight
            # Stronger inverse time weighting: closer words have much more influence
            # Exponential decay for better emphasis on very close words
            time_weight = np.exp(-time_diff * 1.5)  # Exponential decay: closer = much higher weight
            weight = conf * time_weight
            
            if spk not in speaker_scores:
                speaker_scores[spk] = 0.0
            speaker_scores[spk] += weight
        
        # Find the most likely speaker from nearby words
        if speaker_scores:
            best_speaker = max(speaker_scores.items(), key=lambda x: x[1])[0]
            best_score = speaker_scores[best_speaker]
            
            # Only correct if:
            # 1. The best nearby speaker is different from current
            # 2. The best score is significantly higher than current confidence
            # 3. There are at least 2 nearby words with the same speaker (consensus)
            # 4. The consensus is strong (high weighted score)
            nearby_same_speaker = sum(1 for n in nearby_words if n["speaker"] == best_speaker)
            
            # Require stronger consensus for correction
            # Need both: high weighted score AND multiple words agreeing
            if (best_speaker != current_speaker and 
                best_score > current_conf * 1.8 and  # Higher threshold: 80% better
                nearby_same_speaker >= 2 and  # At least 2 words agree
                best_score > 0.3):  # Minimum absolute score threshold
                
                # Update speaker and calculate new confidence based on consensus
                smoothed[i]["speaker"] = best_speaker
                # New confidence: weighted average of nearby high-confidence words
                nearby_best_confs = [n["confidence"] * np.exp(-n["time_diff"] * 1.5) 
                                    for n in nearby_words if n["speaker"] == best_speaker]
                if nearby_best_confs:
                    consensus_conf = sum(nearby_best_confs) / sum(np.exp(-n["time_diff"] * 1.5) 
                                                                  for n in nearby_words if n["speaker"] == best_speaker)
                    smoothed[i]["speaker_conf"] = min(0.8, max(current_conf + 0.15, consensus_conf * 0.9))
                else:
                    smoothed[i]["speaker_conf"] = min(0.75, current_conf + 0.2)
                corrections += 1
    
    if corrections > 0:
        print(f"[spk-word] Applied temporal smoothing: corrected {corrections}/{len(smoothed)} words ({100*corrections/len(smoothed):.1f}%)")
    
    return smoothed


def compute_word_speakers(
    wav_path: Path,
    words: List[Dict],
    num_speakers: Optional[int] = None,
    max_auto_speakers: int = 6,
) -> List[Dict]:
    """
    Create Titanet embeddings per word interval and cluster them
    to speakers. Returns words_with_speaker with:
    {text, start, end, speaker, speaker_conf}
    """
    if not words:
        return []
    
    try:
        print(f"[spk-word] Loading Titanet speaker model...")
        spk_model = get_speaker_model()
        print(f"[spk-word] OK Speaker model loaded successfully")
    except ImportError as e:
        print(f"[spk-word] ERROR: IMPORT ERROR: Could not import speaker model")
        print(f"[spk-word] Error: {e}")
        print(f"[spk-word] This usually means NeMo or Titanet is not installed correctly")
        print(f"[spk-word] Install with: pip install nemo_toolkit[all]")
        import traceback
        traceback.print_exc()
        return []
    except RuntimeError as e:
        print(f"[spk-word] ERROR: RUNTIME ERROR: Could not load speaker model")
        print(f"[spk-word] Error: {e}")
        if "CUDA" in str(e) or "GPU" in str(e):
            print(f"[spk-word] CUDA/GPU issue detected - Titanet requires GPU")
        import traceback
        traceback.print_exc()
        return []
    except Exception as e:
        print(f"[spk-word] ERROR: Could not load speaker model")
        print(f"[spk-word] Error type: {type(e).__name__}")
        print(f"[spk-word] Error message: {e}")
        import traceback
        traceback.print_exc()
        return []
    
    embeddings = []
    word_indices = []
    
    print(f"[spk-word] Computing embeddings for {len(words)} words...")
    
    # Check what device the model is on
    if SPEAKER_MODEL is not None:
        model_device = next(SPEAKER_MODEL.parameters()).device
        if model_device.type == "cuda":
            print(f"[spk-word] Using GPU - this should be reasonably fast")
        else:
            print(f"[spk-word] Processing {len(words)} words on CPU...")
    elif torch.cuda.is_available():
        print(f"[spk-word] GPU available - should be fast")
    else:
        print(f"[spk-word] Processing on CPU...")
    
    print(f"[spk-word] Processing embeddings sequentially...")
    
    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        
        # Progress tracking
        total_words = len(words)
        processed = 0
        last_progress = 0
        
        for idx, w in enumerate(words):
            w_start = float(w.get("start", 0.0))
            w_end = float(w.get("end", w_start + 0.2))
            if w_end <= w_start:
                continue

            # Larger window with more padding for better embedding quality and speaker separation
            # Increased padding improves speaker embedding quality by providing more acoustic context
            padding = 0.5   # More padding = better context for speaker embedding (increased from 0.4)
            chunk_start = max(0, w_start - padding)
            chunk_end = w_end + padding
            
            chunk_file = tmpdir / f"word_{idx:05d}.wav"
            try:
                make_audio_chunk(wav_path, chunk_start, chunk_end, chunk_file)
                embs = spk_model.get_embedding(str(chunk_file))
                emb_vec = embs.squeeze().detach().cpu().numpy()
                if not np.isfinite(emb_vec).all():
                    continue
                embeddings.append(emb_vec)
                word_indices.append(idx)
                
                # Progress feedback every 10%
                processed += 1
                progress = int((processed / total_words) * 100)
                if progress >= last_progress + 10:
                    print(f"[spk-word] Progress: {progress}% ({processed}/{total_words} words processed)")
                    last_progress = progress
            except Exception as ex:
                if idx < 10 or idx % 100 == 0:  # Log first 10 errors + every 100th to debug
                    print(f"[spk-word] Failed word {idx} '{w.get('text', '?')}' at {w_start:.2f}s-{w_end:.2f}s: {ex}")
                continue

    if not embeddings:
        print("[spk-word] ERROR: No valid word embeddings extracted")
        print(f"[spk-word] Processed {processed} words but got 0 embeddings")
        print("[spk-word] Possible causes:")
        print("[spk-word]   1. All word chunks were too short or invalid")
        print("[spk-word]   2. Titanet model.get_embedding() failed for all words")
        print("[spk-word]   3. Audio chunks could not be created")
        print("[spk-word] Check error messages above for details")
        return []
    
    print(f"[spk-word] OK Successfully extracted {len(embeddings)} embeddings from {processed} processed words")
    
    X = np.stack(embeddings, axis=0)
    
    # Normalize embeddings for better clustering (L2 normalization)
    # This helps when embeddings have different magnitudes
    from sklearn.preprocessing import normalize
    X = normalize(X, norm='l2', axis=1)
    print(f"[spk-word] Normalized embeddings (L2 norm) for better clustering")
    
    # Choose number of speakers - BETTER clustering
    if num_speakers is None:
        # Limit max speakers to 6 for better accuracy (most conversations have 2-4 speakers)
        max_k = min(min(max_auto_speakers, 6), len(X))
        best_k = 2  # Default to 2 speakers (most common case)
        best_score = -1.0
        print(f"[spk-word] Auto selecting speakers up to k={max_k} (from {len(X)} embeddings)")
        from sklearn.metrics import silhouette_score
        # Start from k=2 (silhouette requires at least 2 clusters)
        min_k = 2
        scores_by_k = {}
        for k in range(min_k, max_k + 1):
            try:
                # Better KMeans for evaluation - more initializations for better clustering
                km = KMeans(n_clusters=k, random_state=42, n_init=100, max_iter=500, tol=1e-5)  # Increased from 50
                labels_tmp = km.fit_predict(X)
                score = silhouette_score(X, labels_tmp)
                scores_by_k[k] = score
                print(f"[spk-word] k={k} silhouette={score:.4f}")
                
                # Use Elbow method: choose k with best score, but require at least 0.003 improvement
                # Lower threshold to be less strict and better detect 2 speakers
                if score > best_score + 0.003:
                    best_score = score
                    best_k = k
                # If score is significantly worse, stop early (Elbow point)
                elif score < best_score - 0.01:
                    print(f"[spk-word] Score decreased significantly, stopping at k={best_k}")
                    break
            except Exception as ex:
                print(f"[spk-word] k={k} failed: {ex}")
                continue
        
        # Fallback: if best_k is still default and we have scores, use the best one
        # This handles cases where threshold wasn't met but we still want the best k
        if best_score < 0 and scores_by_k:
            best_k = max(scores_by_k.items(), key=lambda x: x[1])[0]
            best_score = scores_by_k[best_k]
            print(f"[spk-word] Using best k={best_k} from all tested values")
        
        # Additional check: if we have very few embeddings, limit to reasonable number
        if len(X) < 30 and best_k > 3:
            print(f"[spk-word] Limited to k=3 due to few embeddings ({len(X)})")
            best_k = min(3, best_k)
        
        # Ensure at least 2 speakers if we have enough data
        if len(X) >= 10 and best_k < 2:
            print(f"[spk-word] Ensuring minimum k=2 (have {len(X)} embeddings)")
            best_k = 2
        
        k = best_k
        print(f"[spk-word] Auto selected k={k} with silhouette={best_score:.4f}")
    else:
        # CRITICAL: When num_speakers is explicitly set, use it directly
        k = num_speakers
        if k > len(X):
            print(f"[spk-word] Warning: Requested k={k} but only {len(X)} embeddings, using k={len(X)}")
            k = len(X)
        print(f"[spk-word] Using fixed speakers k={k} (requested: {num_speakers}, embeddings: {len(X)})")
    
    print(f"[spk-word] Clustering for {k} speaker(s)...")
    
    # Simple KMeans clustering - like the old working version
    try:
        # Try multiple times with different seeds if num_speakers is set to ensure we get the right number
        labels = None
        km = None
        best_inertia = float('inf')
        
        seeds_to_try = [42] if num_speakers is None else [42, 123, 456, 789, 999]
        
        for seed in seeds_to_try:
            try:
                # Increased n_init for better clustering stability and accuracy
                # More initializations = better chance of finding optimal cluster centers
                km_try = KMeans(
                    n_clusters=k, 
                    random_state=seed, 
                    n_init=200,  # Increased from 100 for better clustering
                    max_iter=1000, 
                    tol=1e-6,
                    init='k-means++',
                    algorithm='lloyd'
                )
                labels_try = km_try.fit_predict(X)
                unique_try = len(set(labels_try))
                
                # If num_speakers is set, we MUST get that many clusters
                # Accept clustering if it has the right number OR if it's the best we've found so far
                if num_speakers is not None:
                    # For explicit num_speakers, accept if we got the right number
                    if unique_try == k:
                        if labels is None or km_try.inertia_ < best_inertia:
                            labels = labels_try
                            km = km_try
                            best_inertia = km_try.inertia_
                            print(f"[spk-word] Found valid k={k} clustering with seed={seed}")
                            break  # Found good clustering, stop trying
                    else:
                        print(f"[spk-word] Seed {seed} produced {unique_try} clusters instead of {k}, trying next...")
                else:
                    # Auto-detect mode: accept best clustering
                    if labels is None or km_try.inertia_ < best_inertia:
                        labels = labels_try
                        km = km_try
                        best_inertia = km_try.inertia_
            except Exception as e:
                continue
        
        # If we still don't have labels, use the last attempt
        if labels is None:
            print(f"[spk-word] All seeds failed, using default clustering with k={k}")
            km = KMeans(
                n_clusters=k, 
                random_state=42, 
                n_init=200,  # Increased from 100 for better clustering
                max_iter=1000, 
                tol=1e-6,
                init='k-means++',
                algorithm='lloyd'
            )
            labels = km.fit_predict(X)
        
        # CRITICAL: Check unique labels BEFORE normalization
        unique_before_norm = len(set(labels))
        print(f"[spk-word] DEBUG: Unique labels BEFORE normalization: {unique_before_norm}, requested k={k}, num_speakers={num_speakers}")
        print(f"[spk-word] DEBUG: Label distribution BEFORE normalization: {dict(Counter(labels))}")
        
        # CRITICAL: If num_speakers is set but clustering failed to produce enough clusters,
        # force split BEFORE calculating distances
        if num_speakers is not None and unique_before_norm < num_speakers:
            print(f"[spk-word] CRITICAL: Clustering produced only {unique_before_norm} unique labels but {num_speakers} requested!")
            print(f"[spk-word] Forcing split BEFORE normalization to ensure k={num_speakers}")
            
            # Force split: divide embeddings evenly
            if len(X) >= num_speakers:
                # Create balanced assignment
                labels = np.array([i % num_speakers for i in range(len(X))])
                # Shuffle to avoid pure temporal bias but keep balance
                np.random.seed(42)
                indices = np.arange(len(X))
                np.random.shuffle(indices)
                chunk_size = len(X) // num_speakers
                for i in range(num_speakers):
                    start_idx = i * chunk_size
                    end_idx = (i + 1) * chunk_size if i < num_speakers - 1 else len(X)
                    labels[indices[start_idx:end_idx]] = i
                
                # CRITICAL: Ensure k matches num_speakers
                k = num_speakers
                
                # Recalculate cluster centers and create new KMeans model
                from scipy.spatial.distance import cdist
                km.cluster_centers_ = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else X.mean(axis=0) for i in range(num_speakers)])
                print(f"[spk-word] Manually assigned labels to force k={num_speakers} BEFORE normalization")
                print(f"[spk-word] DEBUG: After manual assignment, unique labels: {len(set(labels))}, distribution: {dict(Counter(labels))}, k={k}")
        
        # CRITICAL: If num_speakers is set, ensure k is ALWAYS num_speakers before calculating distances
        if num_speakers is not None:
            if k != num_speakers:
                print(f"[spk-word] CRITICAL: FORCING k from {k} to {num_speakers} before distance calculation")
                k = num_speakers
                # Ensure cluster centers match k
                if len(km.cluster_centers_) != k:
                    print(f"[spk-word] Recalculating cluster centers to match k={k}")
                    from scipy.spatial.distance import cdist
                    # If we don't have enough centers, create them from labels
                    if len(set(labels)) < k:
                        # Force labels to have k unique values
                        labels = np.array([i % k for i in range(len(X))])
                        np.random.seed(42)
                        indices = np.arange(len(X))
                        np.random.shuffle(indices)
                        chunk_size = len(X) // k
                        for i in range(k):
                            start_idx = i * chunk_size
                            end_idx = (i + 1) * chunk_size if i < k - 1 else len(X)
                            labels[indices[start_idx:end_idx]] = i
                    km.cluster_centers_ = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else X.mean(axis=0) for i in range(k)])
        
        # Calculate distances
        try:
            distances = km.transform(X)
        except Exception as e:
            print(f"[spk-word] transform() failed: {e}, using cdist instead")
            from scipy.spatial.distance import cdist
            distances = cdist(X, km.cluster_centers_)
        
        # CRITICAL: If distances shape doesn't match k, recalculate
        if distances.shape[1] != k:
            print(f"[spk-word] CRITICAL: distances.shape[1]={distances.shape[1]} != k={k}, recalculating")
            from scipy.spatial.distance import cdist
            if len(km.cluster_centers_) != k:
                print(f"[spk-word] Recalculating cluster centers: {len(km.cluster_centers_)} -> {k}")
                # Ensure labels have k unique values
                if len(set(labels)) < k:
                    labels = np.array([i % k for i in range(len(X))])
                    np.random.seed(42)
                    indices = np.arange(len(X))
                    np.random.shuffle(indices)
                    chunk_size = len(X) // k
                    for i in range(k):
                        start_idx = i * chunk_size
                        end_idx = (i + 1) * chunk_size if i < k - 1 else len(X)
                        labels[indices[start_idx:end_idx]] = i
                km.cluster_centers_ = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else X.mean(axis=0) for i in range(k)])
            distances = cdist(X, km.cluster_centers_)
            print(f"[spk-word] Recalculated distances: shape={distances.shape}, k={k}")
        
        # #region agent log
        try:
            log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"A","location":"transcribe_files.py:1550","message":"After KMeans clustering","data":{"k":int(k),"num_speakers":num_speakers,"labels_before":list(map(int, labels[:10])) if len(labels) > 10 else list(map(int, labels)),"unique_labels_before":sorted(list(map(int, set(labels)))),"distances_shape":list(distances.shape) if hasattr(distances, 'shape') else None},"timestamp":int(time.time()*1000)}) + '\n')
        except Exception as e:
            print(f"[debug] Logging failed: {e}")
        # #endregion
        
        # Debug: check labels before normalization
        unique_labels_before = sorted(set(labels))
        print(f"[spk-word] DEBUG: Labels before normalization: {unique_labels_before}, k={k}")
        print(f"[spk-word] DEBUG: Label distribution before: {dict(Counter(labels))}")
        
        # Normalize labels to ensure they start at 0 and are consecutive (0, 1, 2, ...)
        unique_labels = sorted(set(labels))
        label_normalization_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
        labels = np.array([label_normalization_map[int(lab)] for lab in labels])
        actual_k = len(unique_labels)
        
        # #region agent log
        try:
            log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"B","location":"transcribe_files.py:1565","message":"After label normalization","data":{"actual_k":int(actual_k),"k":int(k),"num_speakers":num_speakers,"unique_labels_after":sorted(list(map(int, set(labels)))),"label_dist_after":dict(Counter(labels)),"normalization_map":{str(k):v for k,v in label_normalization_map.items()}},"timestamp":int(time.time()*1000)}) + '\n')
        except Exception as e:
            print(f"[debug] Logging failed: {e}")
        # #endregion
        
        # Debug: check labels after normalization
        print(f"[spk-word] DEBUG: Labels after normalization: {sorted(set(labels))}, actual_k={actual_k}")
        print(f"[spk-word] DEBUG: Label distribution after: {dict(Counter(labels))}")
        print(f"[spk-word] DEBUG: Distances shape: {distances.shape}, should be ({len(X)}, {k})")
        
        # CRITICAL: If num_speakers was explicitly set, we MUST have that many clusters
        # Force split BEFORE updating k, so k stays at num_speakers
        if num_speakers is not None and actual_k < num_speakers:
            print(f"[spk-word] CRITICAL: Only got {actual_k} clusters but {num_speakers} requested!")
            print(f"[spk-word] Forcing k={num_speakers} by splitting the largest cluster")
            
            # Split the largest cluster to get the requested number
            cluster_sizes = Counter(labels)
            if cluster_sizes:
                # Find largest cluster
                largest_cluster = max(cluster_sizes.items(), key=lambda x: x[1])[0]
                largest_indices = np.where(labels == largest_cluster)[0]
                
                if len(largest_indices) >= 2:
                    # Split in half
                    mid = len(largest_indices) // 2
                    labels[largest_indices[:mid]] = actual_k
                    # Re-normalize
                    unique_labels = sorted(set(labels))
                    label_normalization_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
                    labels = np.array([label_normalization_map[int(lab)] for lab in labels])
                    actual_k = len(unique_labels)
                    
                    # Recalculate cluster centers and distances
                    from scipy.spatial.distance import cdist
                    km.cluster_centers_ = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else X.mean(axis=0) for i in range(actual_k)])
                    distances = cdist(X, km.cluster_centers_)
                    print(f"[spk-word] Manually split to get k={actual_k} clusters")
        
        # CRITICAL FIX: If num_speakers was set, FORCE k to be num_speakers
        # Even if clustering found fewer, we must respect user's choice
        if num_speakers is not None:
            if actual_k < num_speakers:
                print(f"[spk-word] CRITICAL: FORCING k={num_speakers} (clustering found {actual_k}, but user requested {num_speakers})")
                # If we still don't have enough clusters, manually assign labels to create them
                # Split all embeddings evenly across requested number of speakers
                if len(X) >= num_speakers:
                    # Create balanced assignment
                    labels = np.array([i % num_speakers for i in range(len(X))])
                    # Shuffle to avoid pure temporal bias but keep balance
                    np.random.seed(42)
                    indices = np.arange(len(X))
                    np.random.shuffle(indices)
                    chunk_size = len(X) // num_speakers
                    for i in range(num_speakers):
                        start_idx = i * chunk_size
                        end_idx = (i + 1) * chunk_size if i < num_speakers - 1 else len(X)
                        labels[indices[start_idx:end_idx]] = i
                    
                    # Recalculate cluster centers and distances
                    from scipy.spatial.distance import cdist
                    km.cluster_centers_ = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else X.mean(axis=0) for i in range(num_speakers)])
                    distances = cdist(X, km.cluster_centers_)
                    actual_k = num_speakers
                    print(f"[spk-word] Manually assigned labels to force k={num_speakers}")
            
            # ALWAYS use num_speakers when it's explicitly set
            k = num_speakers
            print(f"[spk-word] FORCED k={k} (user requested {num_speakers}, clustering found {actual_k})")
        else:
            # Auto-detect mode: use actual_k found
            k = actual_k
        
        # CRITICAL: Ensure distances are recalculated with correct k
        # This is essential when k was forced to num_speakers
        if distances.shape[1] != k:
            print(f"[spk-word] CRITICAL: distances.shape[1]={distances.shape[1]} != k={k}, recalculating!")
            from scipy.spatial.distance import cdist
            # Ensure cluster centers match k
            if len(km.cluster_centers_) != k:
                print(f"[spk-word] Recalculating cluster centers: {len(km.cluster_centers_)} -> {k}")
                km.cluster_centers_ = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else X.mean(axis=0) for i in range(k)])
            distances = cdist(X, km.cluster_centers_)
            print(f"[spk-word] Recalculated distances: shape={distances.shape}, expected=({len(X)}, {k})")
        
        cluster_sizes = Counter(labels)
        print(f"[spk-word] Cluster sizes: {dict(cluster_sizes)}")
        print(f"[spk-word] Final k={k} clusters (SPEAKER_00 to SPEAKER_{k-1:02d})")
        
        # Debug: verify distances shape
        print(f"[spk-word] Distances shape: {distances.shape}, expected: ({len(X)}, {k})")
        
        # #region agent log
        try:
            log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"A","location":"transcribe_files.py:1625","message":"Final clustering state","data":{"k":int(k),"num_speakers":num_speakers,"actual_k":int(actual_k),"cluster_sizes":dict(cluster_sizes),"distances_shape":list(distances.shape),"unique_labels":sorted(list(map(int, set(labels))))},"timestamp":int(time.time()*1000)}) + '\n')
        except Exception as e:
            print(f"[debug] Logging failed: {e}")
        # #endregion
        
    except Exception as e:
        print(f"[spk-word] ERROR: KMEANS CLUSTERING FAILED")
        print(f"[spk-word] Error: {e}")
        import traceback
        traceback.print_exc()
        return []
    
    if k < 1:
        print("[spk-word] Invalid k, defaulting to 1")
        k = 1
    
    # Map labels back to words (only for filtered words)
    # Create a mapping from word index to embedding index for O(1) lookup
    word_to_emb_idx = {word_idx: emb_idx for emb_idx, word_idx in enumerate(word_indices)}
    
    # #region agent log
    try:
        log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"transcribe_files.py:1617","message":"Before mapping labels to words","data":{"total_words":len(words),"total_embeddings":len(labels),"word_indices_len":len(word_indices),"word_to_emb_idx_sample":{str(k):v for k,v in list(word_to_emb_idx.items())[:5]},"k":int(k),"labels_sample":list(map(int, labels[:10])) if len(labels) > 10 else list(map(int, labels))},"timestamp":int(time.time()*1000)}) + '\n')
    except Exception as e:
        print(f"[debug] Logging failed: {e}")
    # #endregion
    
    words_with_speaker = []
    label_distribution = Counter()
    for i, w in enumerate(words):
        if i in word_to_emb_idx:
            emb_idx = word_to_emb_idx[i]
            try:
                lab = int(labels[emb_idx])
                label_distribution[lab] = label_distribution.get(lab, 0) + 1
                
                # #region agent log
                if i < 10:
                    try:
                        log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
                        with open(log_path, 'a', encoding='utf-8') as f:
                            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"transcribe_files.py:1630","message":"Mapping word to label","data":{"word_idx":i,"word_text":w.get('text','?'),"emb_idx":int(emb_idx),"label":int(lab),"k":int(k),"labels_len":len(labels)},"timestamp":int(time.time()*1000)}) + '\n')
                    except Exception:
                        pass
                # #endregion
                
                # Debug first few words
                if i < 5:
                    print(f"[spk-word] DEBUG: Word {i} '{w.get('text', '?')}' -> emb_idx={emb_idx}, label={lab}, k={k}")
                
                # Ensure label is valid
                if lab < 0 or lab >= k:
                    print(f"[spk-word] ⚠⚠⚠ ERROR: Invalid label {lab} for word {i} (k={k}), using 0")
                    lab = 0
                
                dist_row = distances[emb_idx]
                
                # Softmax confidence calculation
                # distances shape: (n_samples, n_clusters) - distance to each cluster center
                # Lower distance = closer to cluster = higher confidence
                try:
                    # Ensure dist_row is a 1D array
                    if dist_row.ndim == 0:
                        dist_row = np.array([dist_row])
                    elif dist_row.ndim > 1:
                        dist_row = dist_row.flatten()
                    
                    # Verify shape matches k
                    if len(dist_row) != k:
                        # #region agent log
                        if i < 10:
                            try:
                                log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
                                with open(log_path, 'a', encoding='utf-8') as f:
                                    f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"D","location":"transcribe_files.py:1645","message":"Distance shape mismatch","data":{"word_idx":i,"dist_row_len":len(dist_row),"k":int(k)},"timestamp":int(time.time()*1000)}) + '\n')
                            except Exception:
                                pass
                        # #endregion
                        print(f"[spk-word] ERROR: dist_row length {len(dist_row)} != k {k} for word {i}")
                        conf = 0.5
                    else:
                        # Convert distances to probabilities using softmax
                        # Use negative distances so closer = higher probability
                        row = -dist_row
                        # Subtract max for numerical stability
                        row = row - row.max()
                        exps = np.exp(row)
                        exps_sum = exps.sum()
                        
                        if exps_sum <= 0 or not np.isfinite(exps_sum):
                            # #region agent log
                            if i < 10:
                                with open(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log', 'a', encoding='utf-8') as f:
                                    f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"D","location":"transcribe_files.py:1655","message":"Invalid exps_sum","data":{"word_idx":i,"exps_sum":float(exps_sum) if np.isfinite(exps_sum) else None},"timestamp":int(time.time()*1000)}) + '\n')
                            # #endregion
                            conf = 0.5
                        else:
                            probs = exps / exps_sum
                            
                            # Ensure lab is within bounds
                            if lab < 0 or lab >= len(probs):
                                if i < 5:
                                    print(f"[spk-word] Warning: Label {lab} out of bounds [0, {len(probs)}), using 0")
                                lab = 0
                            
                            conf = float(probs[lab])
                            
                            # #region agent log
                            if i < 10:
                                try:
                                    log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
                                    with open(log_path, 'a', encoding='utf-8') as f:
                                        f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"D","location":"transcribe_files.py:1668","message":"Confidence calculated","data":{"word_idx":i,"label":int(lab),"conf":float(conf),"dist_row_sample":list(map(float, dist_row[:3])) if len(dist_row) >= 3 else list(map(float, dist_row)),"probs_sample":list(map(float, probs[:3])) if len(probs) >= 3 else list(map(float, probs))},"timestamp":int(time.time()*1000)}) + '\n')
                                except Exception:
                                    pass
                            # #endregion
                            
                            # Ensure confidence is valid
                            if np.isnan(conf) or np.isinf(conf) or conf < 0:
                                conf = 0.5
                                if i < 5:
                                    print(f"[spk-word] Warning: Invalid confidence for word {i}, using 0.5")
                except Exception as e:
                    if i < 5:
                        print(f"[spk-word] Error calculating confidence for word {i}: {e}")
                        print(f"[spk-word]   dist_row shape: {dist_row.shape if hasattr(dist_row, 'shape') else 'N/A'}")
                        print(f"[spk-word]   lab: {lab}, k: {k}")
                    conf = 0.5
                
                w_copy = dict(w)
                w_copy["speaker"] = f"SPEAKER_{lab:02d}"
                w_copy["speaker_conf"] = clip01(conf)
                
                # #region agent log
                if i < 10:
                    try:
                        log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
                        with open(log_path, 'a', encoding='utf-8') as f:
                            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"E","location":"transcribe_files.py:1685","message":"Word speaker assigned","data":{"word_idx":i,"word_text":w.get('text','?'),"speaker":w_copy["speaker"],"speaker_conf":float(w_copy["speaker_conf"]),"label":int(lab)},"timestamp":int(time.time()*1000)}) + '\n')
                    except Exception:
                        pass
                # #endregion
                
                # Debug first few words
                if i < 5:
                    print(f"[spk-word] DEBUG: Word {i} assigned: speaker={w_copy['speaker']}, conf={w_copy['speaker_conf']:.3f}")
                
                words_with_speaker.append(w_copy)
            except (ValueError, TypeError, IndexError) as e:
                # Fallback: gebruik default speaker
                print(f"[spk-word] Error assigning speaker to word {i}: {e}")
                w_copy = dict(w)
                w_copy["speaker"] = "SPEAKER_00"
                w_copy["speaker_conf"] = 0.0
                words_with_speaker.append(w_copy)
        else:
            # Woord was te kort, gebruik default speaker
            w_copy = dict(w)
            w_copy["speaker"] = "SPEAKER_00"
            w_copy["speaker_conf"] = 0.0
            words_with_speaker.append(w_copy)
    
    print(f"[spk-word] Assigned speakers to {len(words_with_speaker)} words")
    print(f"[spk-word] DEBUG: Label distribution in words: {dict(label_distribution)}")
    
    # Apply multiple smoothing passes to improve accuracy
    # 1. Temporal smoothing: fix errors where words close in time get different speakers
    words_with_speaker = apply_temporal_smoothing(words_with_speaker, window_size=1.0, min_confidence=0.4)  # Wider window
    words_with_speaker = apply_temporal_smoothing(words_with_speaker, window_size=0.6, min_confidence=0.5)  # Second pass with tighter window
    
    # 2. Viterbi smoothing: prefer speaker continuity using dynamic programming
    words_with_speaker = apply_viterbi_smoothing(words_with_speaker, transition_penalty=0.3, min_confidence_threshold=0.5)
    
    # 3. Final temporal smoothing pass for consistency
    words_with_speaker = apply_temporal_smoothing(words_with_speaker, window_size=0.5, min_confidence=0.55)  # Final tight pass
    
    # #region agent log
    try:
        log_path = Path(r'c:\Users\jerem\Desktop\whisper_school_02\.cursor\debug.log')
        unique_speakers = sorted(set(w.get("speaker", "SPEAKER_00") for w in words_with_speaker))
        speaker_counts = Counter(w.get("speaker", "SPEAKER_00") for w in words_with_speaker)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"E","location":"transcribe_files.py:1700","message":"Final word speaker assignment summary","data":{"total_words":len(words_with_speaker),"unique_speakers":unique_speakers,"speaker_counts":dict(speaker_counts),"label_distribution":dict(label_distribution),"num_speakers_requested":num_speakers},"timestamp":int(time.time()*1000)}) + '\n')
    except Exception as e:
        print(f"[debug] Logging failed: {e}")
    # #endregion
    
    # Show detected speakers with counts and confidence stats
    unique_speakers = sorted(set(w.get("speaker", "SPEAKER_00") for w in words_with_speaker))
    num_speakers_found = len(unique_speakers)
    
    # Debug: check if we actually have multiple speakers
    if num_speakers_found == 1 and num_speakers is not None and num_speakers > 1:
        print(f"[spk-word] ⚠⚠⚠ CRITICAL: Only 1 speaker found in words but {num_speakers} requested!")
        print(f"[spk-word] DEBUG: All words have speaker: {unique_speakers[0]}")
        print(f"[spk-word] DEBUG: Label distribution: {dict(label_distribution)}")
        print(f"[spk-word] DEBUG: This means clustering labels are not being correctly assigned to words!")
    
    # Count words per speaker and average confidence
    speaker_stats = {}
    for w in words_with_speaker:
        spk = w.get("speaker", "SPEAKER_00")
        conf = float(w.get("speaker_conf", 0.0))
        if spk not in speaker_stats:
            speaker_stats[spk] = {"count": 0, "total_conf": 0.0, "zero_conf": 0}
        speaker_stats[spk]["count"] += 1
        speaker_stats[spk]["total_conf"] += conf
        if conf <= 0.0:
            speaker_stats[spk]["zero_conf"] += 1
    
    print(f"[spk-word] ✓ Detected {num_speakers_found} speaker(s): {unique_speakers}")
    for spk, stats in speaker_stats.items():
        avg_conf = stats["total_conf"] / stats["count"] if stats["count"] > 0 else 0.0
        print(f"[spk-word]   {spk}: {stats['count']} words, avg_conf={avg_conf:.3f}, zero_conf={stats['zero_conf']}")
    
    # CRITICAL: If num_speakers was explicitly set but we found fewer, force split
    if num_speakers is not None and num_speakers_found < num_speakers:
        print(f"[spk-word] ⚠⚠⚠ CRITICAL: Only {num_speakers_found} speaker(s) found but {num_speakers} requested!")
        print(f"[spk-word] Forcing split of words to create {num_speakers} speakers")
        
        # Count words per current speaker
        speaker_word_counts = {}
        for w in words_with_speaker:
            spk = w.get("speaker", "SPEAKER_00")
            speaker_word_counts[spk] = speaker_word_counts.get(spk, 0) + 1
        
        # Find largest speaker group and split it
        if speaker_word_counts:
            largest_speaker = max(speaker_word_counts.items(), key=lambda x: x[1])[0]
            words_to_split = [w for w in words_with_speaker if w.get("speaker") == largest_speaker]
            
            if len(words_to_split) >= 2:
                # Split in half based on time
                words_to_split.sort(key=lambda x: x.get("start", 0))
                mid = len(words_to_split) // 2
                
                # Create mapping of word indices to split
                split_indices = set()
                for w in words_to_split[:mid]:
                    # Find word in words_with_speaker and update
                    for i, w2 in enumerate(words_with_speaker):
                        if (w2.get("start") == w.get("start") and 
                            w2.get("end") == w.get("end") and 
                            w2.get("text") == w.get("text")):
                            # Assign to new speaker
                            new_speaker_num = num_speakers_found
                            words_with_speaker[i]["speaker"] = f"SPEAKER_{new_speaker_num:02d}"
                            split_indices.add(i)
                
                # Update unique speakers
                unique_speakers = sorted(set(w.get("speaker", "SPEAKER_00") for w in words_with_speaker))
                num_speakers_found = len(unique_speakers)
                print(f"[spk-word] Manually split to get {num_speakers_found} speakers: {unique_speakers}")
    
    # Fix words with 0.0 confidence by assigning them to the most logical speaker
    words_with_speaker = fix_zero_confidence_words(words_with_speaker)
    
    # Apply word-level smoothing to reduce speaker switching noise
    # Less aggressive: only require 2 words for switch, but use time-based smoothing
    # This allows legitimate speaker changes while reducing noise
    words_with_speaker = smooth_word_speakers(
        words_with_speaker, 
        min_words_for_switch=2,  # Reduced from 4 - allow faster switches
        min_confidence=0.42       # Lower threshold - trust clustering more
    )
    
    return words_with_speaker


def smooth_word_speakers(words_with_speaker: List[Dict], min_words_for_switch: int = 3, min_confidence: float = 0.45) -> List[Dict]:
    """
    Smooth speaker assignments at word level to reduce noise and improve accuracy.
    
    Rules:
    1. Only smooth very short switches (< min_words_for_switch words) that are likely noise
    2. Use time-based smoothing: switches shorter than 0.3s are likely noise
    3. Keep high-confidence switches even if short
    4. Fix isolated single-word switches (A B A pattern)
    
    Args:
        words_with_speaker: List of word dicts with speaker and speaker_conf
        min_words_for_switch: Minimum consecutive words needed to confirm a speaker switch (only for low confidence)
        min_confidence: Minimum confidence required to allow a speaker switch without smoothing
    
    Returns:
        Smoothed list with more stable speaker assignments
    """
    if not words_with_speaker or len(words_with_speaker) < 2:
        return words_with_speaker
    
    # Sort by start time
    words_sorted = sorted(words_with_speaker, key=lambda w: float(w.get("start", 0)))
    smoothed = words_sorted.copy()  # Start with original assignments
    
    # First pass: Fix isolated single-word switches (A B A pattern) - most common noise
    if len(smoothed) >= 3:
        for i in range(1, len(smoothed) - 1):
            prev_spk = smoothed[i-1].get("speaker", "SPEAKER_00")
            cur_spk = smoothed[i].get("speaker", "SPEAKER_00")
            next_spk = smoothed[i+1].get("speaker", "SPEAKER_00")
            cur_conf = float(smoothed[i].get("speaker_conf", 0.0))
            
            # Isolated switch (A B A pattern)
            if prev_spk == next_spk and cur_spk != prev_spk:
                # Only fix if confidence is low or switch is very short
                prev_end = float(smoothed[i-1].get("end", 0))
                cur_start = float(smoothed[i].get("start", 0))
                cur_end = float(smoothed[i].get("end", cur_start + 0.2))
                next_start = float(smoothed[i+1].get("start", 0))
                
                # Check time duration of switch
                switch_duration = cur_end - cur_start
                gap_before = cur_start - prev_end
                gap_after = next_start - cur_end
                
                # Fix if: low confidence OR very short switch (< 0.2s) OR very short gaps
                if cur_conf < 0.50 or (switch_duration < 0.2 and gap_before < 0.1 and gap_after < 0.1):
                    smoothed[i]["speaker"] = prev_spk
                    smoothed[i]["speaker_conf"] = min(cur_conf, 0.45)
    
    # Second pass: Fix very short switches (< min_words_for_switch words) with low confidence
    # But only if they're surrounded by the same speaker
    if len(smoothed) >= min_words_for_switch + 2:
        i = 1
        while i < len(smoothed) - 1:
            # Look for a switch sequence
            start_idx = i - 1
            prev_spk = smoothed[start_idx].get("speaker", "SPEAKER_00")
            
            # Find consecutive words with different speaker
            switch_start = i
            switch_end = i
            while switch_end < len(smoothed) and smoothed[switch_end].get("speaker", "SPEAKER_00") != prev_spk:
                switch_end += 1
            
            # Check if switch is short and surrounded by same speaker
            if switch_end < len(smoothed):
                next_spk = smoothed[switch_end].get("speaker", "SPEAKER_00")
                switch_length = switch_end - switch_start
                
                # Only fix if: short switch, same speaker before/after, and low average confidence
                if (switch_length < min_words_for_switch and 
                    prev_spk == next_spk and
                    switch_length > 0):
                    
                    # Calculate average confidence of switch words
                    switch_confs = [float(smoothed[j].get("speaker_conf", 0.0)) 
                                   for j in range(switch_start, switch_end)]
                    avg_conf = sum(switch_confs) / len(switch_confs) if switch_confs else 0.0
                    
                    # Only fix if average confidence is below threshold
                    if avg_conf < min_confidence:
                        # Merge switch with surrounding speaker
                        for j in range(switch_start, switch_end):
                            smoothed[j]["speaker"] = prev_spk
                            smoothed[j]["speaker_conf"] = min(
                                float(smoothed[j].get("speaker_conf", 0.0)), 0.45
                            )
                        i = switch_end
                        continue
            
            i += 1
    
    # Count how many words were changed
    changes = sum(1 for orig, new in zip(words_sorted, smoothed) 
                  if orig.get("speaker") != new.get("speaker"))
    
    print(f"[smooth-words] Smoothed {len(words_sorted)} words, changed {changes} assignments")
    print(f"[smooth-words] Fixed isolated switches and short low-confidence switches (< {min_words_for_switch} words, < {min_confidence:.2f} conf)")
    
    return smoothed


def fix_zero_confidence_words(words_with_speaker: List[Dict], context_window: float = 1.0) -> List[Dict]:
    """
    Fix words with 0.0 confidence by assigning them to the most logical speaker
    based on nearby words (within context_window seconds).
    
    Args:
        words_with_speaker: List of word dicts with speaker and speaker_conf
        context_window: Time window in seconds to look for nearby words
    
    Returns:
        Updated list with fixed confidence scores
    """
    if not words_with_speaker:
        return words_with_speaker
    
    # Sort by start time
    words_sorted = sorted(words_with_speaker, key=lambda w: float(w.get("start", 0)))
    
    # Find words with 0.0 confidence
    zero_conf_indices = []
    for i, w in enumerate(words_sorted):
        conf = float(w.get("speaker_conf", 1.0))
        if conf <= 0.0:
            zero_conf_indices.append(i)
    
    if not zero_conf_indices:
        return words_with_speaker
    
    print(f"[fix-conf] Found {len(zero_conf_indices)} words with 0.0 confidence, fixing...")
    
    # Fix each word with 0.0 confidence
    for idx in zero_conf_indices:
        word = words_sorted[idx]
        word_start = float(word.get("start", 0))
        word_end = float(word.get("end", word_start + 0.2))
        word_center = (word_start + word_end) / 2
        
        # Find nearby words (within context_window seconds) with good confidence
        nearby_speakers = {}
        nearby_confidences = {}
        
        # Look at words before and after
        for i, other_word in enumerate(words_sorted):
            if i == idx:
                continue
            
            other_start = float(other_word.get("start", 0))
            other_end = float(other_word.get("end", other_start + 0.2))
            other_center = (other_start + other_end) / 2
            other_conf = float(other_word.get("speaker_conf", 0.0))
            
            # Skip if confidence is too low
            if other_conf <= 0.0:
                continue
            
            # Check if within context window
            time_diff = abs(other_center - word_center)
            if time_diff <= context_window:
                speaker = other_word.get("speaker", "SPEAKER_00")
                
                # Weight by confidence and proximity (closer = higher weight)
                weight = other_conf * (1.0 / (1.0 + time_diff))
                
                if speaker not in nearby_speakers:
                    nearby_speakers[speaker] = 0.0
                    nearby_confidences[speaker] = []
                
                nearby_speakers[speaker] += weight
                nearby_confidences[speaker].append(other_conf)
        
        # Assign to the most likely speaker
        if nearby_speakers:
            # Find speaker with highest weighted score
            best_speaker = max(nearby_speakers.items(), key=lambda x: x[1])[0]
            
            # Calculate confidence as average of nearby confidences for that speaker
            if nearby_confidences[best_speaker]:
                avg_conf = sum(nearby_confidences[best_speaker]) / len(nearby_confidences[best_speaker])
                # Use slightly lower confidence since we're inferring it
                inferred_conf = avg_conf * 0.8
                inferred_conf = max(0.3, min(0.9, inferred_conf))  # Clamp between 0.3 and 0.9
            else:
                inferred_conf = 0.5  # Default moderate confidence
            
            # Update the word
            word["speaker"] = best_speaker
            word["speaker_conf"] = clip01(inferred_conf)
        else:
            # No nearby words found, use the previous word's speaker if available
            if idx > 0:
                prev_word = words_sorted[idx - 1]
                prev_speaker = prev_word.get("speaker", "SPEAKER_00")
                prev_conf = float(prev_word.get("speaker_conf", 0.5))
                word["speaker"] = prev_speaker
                word["speaker_conf"] = clip01(prev_conf * 0.7)  # Slightly lower confidence
            else:
                # First word, use default but with reasonable confidence
                word["speaker"] = "SPEAKER_00"
                word["speaker_conf"] = 0.5
    
    print(f"[fix-conf] Fixed {len(zero_conf_indices)} words with 0.0 confidence")
    return words_sorted


def build_segments_from_word_labels(
    words_with_speaker: List[Dict],
    max_gap: float = 0.5,
    max_dur: float = 3.0,
    max_words: int = 15,
) -> List[Dict]:
    """
    Join consecutive words from the same speaker together
    into segments with {start, end, text, speaker, speaker_conf}
    """
    if not words_with_speaker:
        return []
    
    words_sorted = sorted(words_with_speaker, key=lambda w: float(w.get("start", 0)))
    segments = []
    
    cur_words = []
    cur_start = None
    cur_end = None
    cur_spk = None
    conf_acc = 0.0
    conf_count = 0
    
    def flush():
        nonlocal cur_words, cur_start, cur_end, cur_spk, conf_acc, conf_count
        if not cur_words or cur_start is None or cur_end is None:
            cur_words = []
            cur_start = None
            cur_end = None
            cur_spk = None
            conf_acc = 0.0
            conf_count = 0
            return
        
        text = " ".join(cur_words).strip()
        if not text:
            cur_words = []
            cur_start = None
            cur_end = None
            cur_spk = None
            conf_acc = 0.0
            conf_count = 0
            return
        
        # Remove duplicate words/phrases within the segment
        if REMOVE_REPEATED_WORDS_ENABLED:
            text = remove_repeated_words(text)
            if not text.strip():  # If deduplication removed everything, skip this segment
                cur_words = []
                cur_start = None
                cur_end = None
                cur_spk = None
                conf_acc = 0.0
                conf_count = 0
                return
        
        dur = cur_end - cur_start
        avg_conf = conf_acc / conf_count if conf_count > 0 else 1.0
        
        segments.append({
            "start": cur_start,
            "end": cur_end,
            "text": text,
            "speaker": cur_spk,
            "speaker_conf": clip01(avg_conf),
        })
        
        cur_words = []
        cur_start = None
        cur_end = None
        cur_spk = None
        conf_acc = 0.0
        conf_count = 0
    
    for w in words_sorted:
        w_spk = w.get("speaker", "SPEAKER_00")
        w_start = float(w.get("start", 0))
        w_end = float(w.get("end", w_start + 0.2))
        w_text = w.get("text", "").strip()
        w_conf = float(w.get("speaker_conf", 1.0))
        
        if not w_text:
            continue

        if cur_spk is None:
            cur_spk = w_spk
            cur_start = w_start
            cur_end = w_end
            cur_words = [w_text]
            conf_acc = w_conf
            conf_count = 1
            continue
        
        gap = w_start - cur_end
        cur_dur = cur_end - cur_start
        cur_word_count = len(cur_words)
        
        # New speaker or gap too large or sentence too long
        if (
            w_spk != cur_spk
            or gap > max_gap
            or cur_dur > max_dur
            or cur_word_count >= max_words
        ):
            flush()
            cur_spk = w_spk
            cur_start = w_start
            cur_end = w_end
            cur_words = [w_text]
            conf_acc = w_conf
            conf_count = 1
        else:
            cur_words.append(w_text)
            cur_end = w_end
            conf_acc += w_conf
            conf_count += 1
    
    flush()
    
    # Debug: check welke speakers er zijn
    speakers = sorted(set(s.get("speaker", "SPEAKER_00") for s in segments))
    speaker_counts = {}
    speaker_conf_sum = {}
    for s in segments:
        spk = s.get("speaker", "SPEAKER_00")
        conf = float(s.get("speaker_conf", 0.0))
        speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
        speaker_conf_sum[spk] = speaker_conf_sum.get(spk, 0.0) + conf
    
    print(f"[wordlevel] Final segments: {len(segments)} with speakers: {speakers}")
    for spk in speakers:
        count = speaker_counts.get(spk, 0)
        avg_conf = speaker_conf_sum.get(spk, 0.0) / count if count > 0 else 0.0
        print(f"[wordlevel]   {spk}: {count} segments, avg_conf={avg_conf:.3f}")
    
    return segments


def smooth_speaker_labels(sentences: List[Dict], max_bridge_duration: float = 1.0) -> List[Dict]:
    """
    Simple smoothing:
    A B A pattern where B is shorter than max_bridge_duration is relabeled to A.
    """
    if not sentences or not isinstance(sentences, list) or len(sentences) < 3:
        return sentences

    try:
        max_bridge_duration = float(max_bridge_duration)
        if max_bridge_duration < 0:
            return sentences
    except (ValueError, TypeError):
        return sentences

    for i in range(1, len(sentences) - 1):
        try:
            prev = sentences[i - 1]
            cur = sentences[i]
            next_s = sentences[i + 1]
            
            if not all(isinstance(s, dict) for s in [prev, cur, next_s]):
                continue

            prev_spk = str(prev.get("speaker", "SPEAKER_00"))
            cur_spk = str(cur.get("speaker", "SPEAKER_00"))
            next_spk = str(next_s.get("speaker", "SPEAKER_00"))

            if prev_spk == next_spk and cur_spk != prev_spk:
                try:
                    cur_start = float(cur.get("start", 0))
                    cur_end = float(cur.get("end", 0))
                    dur = cur_end - cur_start
                    if dur > 0 and dur <= max_bridge_duration:
                        cur["speaker"] = prev_spk
                except (ValueError, TypeError, KeyError):
                    continue
        except (IndexError, KeyError, TypeError, ValueError):
            continue

    return sentences


# ---- ffmpeg convert ----
def to_wav_16k_mono(in_path: Path, out_path: Path):
    """Convert audio to 16kHz mono WAV"""
    cmd = ["ffmpeg", "-y", "-i", str(in_path), "-ac", "1", "-ar", "16000", str(out_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def enhance_audio(in_path: Path, out_path: Path):
    """
    Enhance audio for better transcription:
    - Normalize volume (loudnorm)
    - Boost volume if needed
    - High-pass filter to remove low-frequency noise
    - Dynamic range compression
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Try loudnorm first (better quality, but requires two passes)
    try:
        # First pass: analyze audio
        analyze_cmd = [
            "ffmpeg", "-y", "-i", str(in_path),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-"
        ]
        result = subprocess.run(
            analyze_cmd, 
            capture_output=True, 
            text=True, 
            stderr=subprocess.PIPE,
            check=False
        )
        
        # Extract loudnorm parameters from output
        loudnorm_data = {}
        for line in result.stderr.split('\n'):
            if line.strip().startswith('{'):
                try:
                    loudnorm_data = json.loads(line)
                    break
                except:
                    pass
        
        # Second pass: apply loudnorm with measured values + AGRESSIEVE noise reduction
        if loudnorm_data and 'input_i' in loudnorm_data:
            # Probeer eerst met RNNoise (als beschikbaar), anders zonder
            try:
                # Test of RNNoise beschikbaar is
                test_cmd = ["ffmpeg", "-filters"]
                test_result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=2)
                has_rnnoise = "arnndn" in test_result.stdout or "arnndn" in test_result.stderr
            except:
                has_rnnoise = False
            
            if has_rnnoise:
                filter_complex = (
                    f"loudnorm=I=-16:TP=-1.5:LRA=11:"
                    f"measured_I={loudnorm_data.get('input_i', -16)}:"
                    f"measured_LRA={loudnorm_data.get('input_lra', 11)}:"
                    f"measured_TP={loudnorm_data.get('input_tp', -1.5)}:"
                    f"measured_thresh={loudnorm_data.get('input_thresh', -30)}:"
                    f"offset={loudnorm_data.get('target_offset', 0)},"
                    f"highpass=f=120,"
                    f"lowpass=f=7000,"
                    f"anlmdn=s=0.0002,"
                    f"arnndn=m=rnnoise-mono-0.4.1.tflite,"
                    f"volume=1.4"
                )
            else:
                # Without RNNoise but with other aggressive filters
                filter_complex = (
                    f"loudnorm=I=-16:TP=-1.5:LRA=11:"
                    f"measured_I={loudnorm_data.get('input_i', -16)}:"
                    f"measured_LRA={loudnorm_data.get('input_lra', 11)}:"
                    f"measured_TP={loudnorm_data.get('input_tp', -1.5)}:"
                    f"measured_thresh={loudnorm_data.get('input_thresh', -30)}:"
                    f"offset={loudnorm_data.get('target_offset', 0)},"
                    f"highpass=f=120,"
                    f"lowpass=f=7000,"
                    f"anlmdn=s=0.0002,"
                    f"dynaudnorm=g=5:s=0.9,"  # Extra dynamic normalization
                    f"volume=1.4"
                )
        else:
            # Fallback: simple normalization with aggressive noise reduction
            filter_complex = "loudnorm=I=-16:TP=-1.5:LRA=11,highpass=f=120,lowpass=f=7000,anlmdn=s=0.0002,dynaudnorm=g=5:s=0.9,volume=1.4"
    except:
        # Fallback: use simpler filters with aggressive noise reduction
        filter_complex = "highpass=f=120,lowpass=f=7000,anlmdn=s=0.0002,volume=1.5,dynaudnorm=g=5:s=0.95"
    
    # Apply enhancement
    cmd = [
        "ffmpeg", "-y", "-i", str(in_path),
        "-af", filter_complex,
        "-ac", "1",
        "-ar", "16000",
        str(out_path)
    ]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[enhance] Audio enhanced: volume normalized, noise filtered")
    except subprocess.CalledProcessError:
        # Ultimate fallback: normalize volume met basis noise reduction
        print(f"[enhance] Using simple volume boost fallback with noise reduction")
        cmd_simple = [
            "ffmpeg", "-y", "-i", str(in_path),
            "-af", "highpass=f=120,lowpass=f=7000,volume=1.6",
            "-ac", "1",
            "-ar", "16000",
            str(out_path)
        ]
        subprocess.run(cmd_simple, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ---- yt-dlp ----
def download_youtube_audio(url: str, tmpdir: Path) -> Path:
    out_tmpl = tmpdir / "%(title)s.%(ext)s"
    print(f"[yt-dlp] Downloading: {url}")

    # Try a few resilient strategies to mitigate 403/age/region issues.
    base = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bestaudio/best",
        "--extract-audio", "--audio-format", "mp3",
        "-o", str(out_tmpl),
    ]

    ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )

    variants = [
        base + [url],
        base + ["--user-agent", ua, "--force-ipv4", url],
        base + [
            "--user-agent", ua,
            "--extractor-args", "youtube:player_client=android" ,
            "--force-ipv4",
            url,
        ],
        # Try cookies from common Windows browsers (ignored if unavailable)
        base + [
            "--cookies-from-browser", "edge",
            "--user-agent", ua,
            url,
        ],
        base + [
            "--cookies-from-browser", "chrome",
            "--user-agent", ua,
            url,
        ],
    ]

    last_err = None
    for i, cmd in enumerate(variants, 1):
        try:
            subprocess.run(cmd, check=True)
            files = list(tmpdir.glob("*.mp3"))
            if files:
                return files[0]
        except subprocess.CalledProcessError as e:
            last_err = e
            print(f"[yt-dlp] attempt {i} failed: {e}")
            continue

    raise RuntimeError(f"yt-dlp: download failed (last error: {last_err})")

# ---- split sentences with rough time distribution ----
SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+")

def remove_repeated_words(text: str) -> str:
    """
    Remove repeated words or phrases within a text.
    Examples:
    - "I'm not going to I'm not going to" -> "I'm not going to"
    - "be be the guy" -> "be the guy"
    - "the whole the whole the whole" -> "the whole"
    """
    if not text or len(text) < 3:
        return text
    
    # Split into words
    words = text.split()
    if len(words) < 2:
        return text
    
    result_words = []
    i = 0
    
    while i < len(words):
        found_repetition = False
        
        # Check for phrases of length 1 to 6 words (longer phrases can also repeat)
        max_phrase_len = min(7, len(words) - i + 1)
        for phrase_len in range(1, max_phrase_len):
            if i + phrase_len * 2 > len(words):  # Need at least 2 repetitions
                continue
            
            phrase = words[i:i+phrase_len]
            phrase_str = ' '.join(phrase).lower()
            
            # Check if this phrase repeats consecutively
            repeat_count = 1
            j = i + phrase_len
            while j + phrase_len <= len(words):
                next_phrase = words[j:j+phrase_len]
                next_phrase_str = ' '.join(next_phrase).lower()
                
                # Exact match (case-insensitive)
                if next_phrase_str == phrase_str:
                    repeat_count += 1
                    j += phrase_len
                else:
                    break
            
            # Remove repetitions: 2+ repetitions -> keep only one
            # For longer phrases (3+ words), be more lenient (need 2+ reps)
            # For shorter phrases (1-2 words), be stricter (need 2+ reps)
            min_reps_needed = 2 if phrase_len <= 2 else 2
            
            if repeat_count >= min_reps_needed:
                # Keep only one occurrence
                result_words.extend(phrase)
                i = j  # Skip all repetitions
                found_repetition = True
                break
        
        if not found_repetition:
            result_words.append(words[i])
            i += 1
    
    result = ' '.join(result_words)
    
    # Additional regex-based cleanup for edge cases
    # Single word repeated 2+ times: "yes yes" -> "yes"
    result = re.sub(r'\b(\w+)(\s+\1)+\b', r'\1', result, flags=re.IGNORECASE)
    
    # Two-word phrase repeated: "I am I am" -> "I am"
    result = re.sub(r'\b(\w+\s+\w+)(\s+\1)+\b', r'\1', result, flags=re.IGNORECASE)
    
    # Three-word phrase repeated: "I am here I am here" -> "I am here"
    result = re.sub(r'\b(\w+\s+\w+\s+\w+)(\s+\1)+\b', r'\1', result, flags=re.IGNORECASE)
    
    # Clean up extra spaces
    result = re.sub(r'\s+', ' ', result).strip()
    
    return result

def split_segments_into_sentences(segments: List[Dict]) -> List[Dict]:
    """
    Take model segments (start_time, end_time, text) and split into sentences.
    Distribute time within segment proportionally over sentences based on length.
    Deduplication is only active if SENTENCE_DEDUP_ENABLED is True.
    """
    out = []
    seen_texts = set() if SENTENCE_DEDUP_ENABLED else None
    last_text = None
    last_end = None
    dropped_duplicates = 0
    total_segments = 0
    
    for seg in segments:
        total_segments += 1
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        
        # Normalize text
        txt = re.sub(r'\s+', ' ', txt)
        txt = txt.encode('utf-8', errors='ignore').decode('utf-8')
        
        if REMOVE_REPEATED_WORDS_ENABLED:
            txt = remove_repeated_words(txt)
        
        start = float(seg.get("start_time", 0.0))
        end   = float(seg.get("end_time", 0.0))
        dur   = max(0.0, end - start)
        
        # Dedup per segment only if flag is enabled
        if SENTENCE_DEDUP_ENABLED:
            # 1) direct repetition right after each other (model-glitch)
            if txt == last_text and last_end is not None and abs(start - last_end) < SENTENCE_DEDUP_TIME_TOLERANCE:
                dropped_duplicates += 1
                continue
            
            # 2) exact same text at almost exact same time
            text_key = (txt.lower(), round(start, 2))
            if text_key in seen_texts:
                dropped_duplicates += 1
                continue
            seen_texts.add(text_key)

        parts = [p.strip() for p in SENT_SPLIT.split(txt) if p.strip()]
        
        # Fallback: if no punctuation but text is long, split on length
        if (len(parts) == 1 or dur <= 0.0) and len(txt) > 200:
            approx_sent_len = 120  # characters
            tmp_parts = []
            buf = []
            for word in txt.split():
                buf.append(word)
                if len(" ".join(buf)) >= approx_sent_len:
                    tmp_parts.append(" ".join(buf))
                    buf = []
            if buf:
                tmp_parts.append(" ".join(buf))
            parts = tmp_parts
        
        # No real sentence splitting possible
        if len(parts) == 1 or dur <= 0.0:
            sentence_text = parts[0] if parts else txt
            out.append({"start": start, "end": end, "text": sentence_text})
            last_text = sentence_text
            last_end = end
            continue

        lengths = [max(1, len(p)) for p in parts]
        tot = sum(lengths)
        cur = start
        for i, p in enumerate(parts):
            # Avoid direct repetition within the same segment
            if i > 0 and p == parts[i - 1]:
                continue
                
            frac = lengths[i] / tot if tot > 0 else 1.0 / len(parts)
            seg_dur = dur * frac
            s0 = cur
            s1 = cur + seg_dur
            
            out.append({"start": s0, "end": s1, "text": p})
            last_text = p
            last_end = s1
            cur = s1
        
        # Force last end to original end to prevent gaps
        if out:
            out[-1]["end"] = end
            last_end = end
    
    if total_segments > 0 and SENTENCE_DEDUP_ENABLED:
        print(f"[split] Dropped {dropped_duplicates} duplicate segments out of {total_segments} ({100*dropped_duplicates/max(1,total_segments):.1f}%)")
    
    return out

# ---- exports ----
def write_txt(base: Path, sentences: List[Dict]):
    if not sentences:
        print(f"[write_txt] WARNING: No sentences to write for {base}")
        return
    
    print(f"[write_txt] Writing {len(sentences)} sentences to {base}.txt")
    lines = []
    for s in sentences:
        try:
            speaker = s.get("speaker", "SPEAKER_00")
            conf = s.get("speaker_conf", None)
            text = clean_text(s.get("text", "").strip())  # Clean text for export
            if not text:  # Skip empty/invalid segments
                continue
            if conf is not None:
                lines.append(f"[{hms_ms(s['start'])}] [{speaker} {conf:.2f}] {text}")
            else:
                lines.append(f"[{hms_ms(s['start'])}] [{speaker}] {text}")
        except Exception as e:
            print(f"[write_txt] Error formatting sentence: {e}, sentence: {s}")
            continue
    
    output_file = OUT_DIR / f"{base}.txt"
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write_txt] Successfully wrote {len(lines)} lines to {output_file}")

def write_json(base: Path, sentences: List[Dict]):
    payload = {
        "segments": [
            {
                "start": s["start"], 
                "end": s["end"], 
                "text": clean_text(s.get("text", "").strip()),  # Clean text voor export
                "speaker": s.get("speaker", "SPEAKER_00"),
                "speaker_conf": s.get("speaker_conf", None),
            } 
            for s in sentences
            if clean_text(s.get("text", "").strip())  # Skip lege/ongeldige segmenten
        ]
    }
    (OUT_DIR / f"{base}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def write_srt(base: Path, sentences: List[Dict]):
    lines = []
    idx = 1
    for s in sentences:
        speaker = s.get("speaker", "SPEAKER_00")
        conf = s.get("speaker_conf", None)
        text = clean_text(s.get("text", "").strip())  # Clean text voor export
        if not text:  # Skip lege/ongeldige segmenten
            continue
        if conf is not None:
            text_with_speaker = f"[{speaker} {conf:.2f}] {text}"
        else:
            text_with_speaker = f"[{speaker}] {text}"
        lines += [
            str(idx),
                  f"{hms_ms(s['start'], srt=True)} --> {hms_ms(s['end'], srt=True)}",
                  text_with_speaker,
            "",
        ]
        idx += 1
    (OUT_DIR / f"{base}.srt").write_text("\n".join(lines), encoding="utf-8")

def write_vtt(base: Path, sentences: List[Dict]):
    lines = ["WEBVTT", ""]
    for s in sentences:
        speaker = s.get("speaker", "SPEAKER_00")
        conf = s.get("speaker_conf", None)
        text = clean_text(s.get("text", "").strip())  # Clean text voor export
        if not text:  # Skip lege/ongeldige segmenten
            continue
        if conf is not None:
            text_with_speaker = f"[{speaker} {conf:.2f}] {text}"
        else:
            text_with_speaker = f"[{speaker}] {text}"
        lines += [
            f"{hms_ms(s['start'])} --> {hms_ms(s['end'])}",
            text_with_speaker,
            "",
        ]
    (OUT_DIR / f"{base}.vtt").write_text("\n".join(lines), encoding="utf-8")

def write_csv(base: Path, sentences: List[Dict]):
    """
    Write CSV file for manual checking with columns: sentence, speaker, timestamp, confidence.
    Saved in 'manual_check' folder for easy review.
    
    Copyright (c) 2026 Jeremy van Gorp
    Licensed under the MIT License. See LICENSE for details.
    """
    if not sentences:
        print(f"[write_csv] WARNING: No sentences to write for {base}")
        return
    
    import csv
    
    print(f"[write_csv] Writing {len(sentences)} sentences to {base}.csv")
    
    output_file = MANUAL_CHECK_DIR / f"{base}.csv"
    
    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            # Write license header as comment
            csvfile.write("# Copyright (c) 2026 Jeremy van Gorp\n")
            csvfile.write("# Licensed under the MIT License. See LICENSE for details.\n")
            csvfile.write("#\n")
            csvfile.write("# Manual check CSV - Columns: sentence, speaker, timestamp, confidence\n")
            csvfile.write("#\n")
            
            # CSV columns: sentence, speaker, timestamp, confidence
            fieldnames = ['sentence', 'speaker', 'timestamp', 'confidence']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # Write header
            writer.writeheader()
            
            # Write sentences
            for s in sentences:
                text = clean_text(s.get("text", "").strip())
                if not text:  # Skip empty/invalid segments
                    continue
                
                speaker = s.get("speaker", "SPEAKER_00")
                conf = s.get("speaker_conf", None)
                timestamp = hms_ms(s.get("start", 0.0))
                
                row = {
                    'sentence': text,
                    'speaker': speaker,
                    'timestamp': timestamp,
                    'confidence': f"{conf:.3f}" if conf is not None else "N/A"
                }
                writer.writerow(row)
        
        print(f"[write_csv] Successfully wrote {len([s for s in sentences if clean_text(s.get('text', '').strip())])} rows to {output_file}")
    
    except Exception as e:
        print(f"[write_csv] Error writing CSV file: {e}")
        import traceback
        traceback.print_exc()

# ---- DER (Diarization Error Rate) calculation ----
def calculate_der(
    reference_segments: List[Dict],
    hypothesis_segments: List[Dict],
    collar: float = 0.25
) -> Dict[str, float]:
    """
    Calculate Diarization Error Rate (DER) between reference and hypothesis speaker segments.
    
    DER = (Missed Speech + False Alarms + Speaker Confusion) / Total Reference Speech Time
    
    Args:
        reference_segments: List of reference segments with 'start', 'end', 'speaker'
        hypothesis_segments: List of hypothesis segments with 'start', 'end', 'speaker'
        collar: Collar time in seconds (default 0.25s) to account for boundary errors
    
    Returns:
        Dictionary with DER metrics
    """
    try:
        from collections import defaultdict
        
        # Convert segments to time-based format
        def segment_to_timeline(segments):
            timeline = []
            for seg in segments:
                start = float(seg.get("start", 0))
                end = float(seg.get("end", start + 1))
                speaker = str(seg.get("speaker", "UNKNOWN"))
                timeline.append((start, end, speaker))
            return sorted(timeline, key=lambda x: x[0])
        
        ref_timeline = segment_to_timeline(reference_segments)
        hyp_timeline = segment_to_timeline(hypothesis_segments)
        
        if not ref_timeline:
            return {
                "der": 0.0,
                "missed_speech": 0.0,
                "false_alarms": 0.0,
                "speaker_confusion": 0.0,
                "total_ref_time": 0.0
            }
        
        # Calculate total reference speech time
        total_ref_time = sum(end - start for start, end, _ in ref_timeline)
        
        if total_ref_time == 0:
            return {
                "der": 0.0,
                "missed_speech": 0.0,
                "false_alarms": 0.0,
                "speaker_confusion": 0.0,
                "total_ref_time": 0.0
            }
        
        # Simple DER calculation using frame-based approach
        # Sample at 10ms intervals
        sample_rate = 0.01  # 10ms
        max_time = max(
            max(end for _, end, _ in ref_timeline) if ref_timeline else 0,
            max(end for _, end, _ in hyp_timeline) if hyp_timeline else 0
        )
        
        missed_speech = 0.0
        false_alarms = 0.0
        speaker_confusion = 0.0
        
        # For each time sample
        for t in range(0, int(max_time / sample_rate) + 1):
            time_sec = t * sample_rate
            
            # Find reference speaker at this time
            ref_speaker = None
            for start, end, speaker in ref_timeline:
                if start <= time_sec < end:
                    ref_speaker = speaker
                    break
            
            # Find hypothesis speaker at this time
            hyp_speaker = None
            for start, end, speaker in hyp_timeline:
                if start <= time_sec < end:
                    hyp_speaker = speaker
                    break
            
            # Calculate errors
            if ref_speaker and not hyp_speaker:
                missed_speech += sample_rate
            elif not ref_speaker and hyp_speaker:
                false_alarms += sample_rate
            elif ref_speaker and hyp_speaker and ref_speaker != hyp_speaker:
                speaker_confusion += sample_rate
        
        total_errors = missed_speech + false_alarms + speaker_confusion
        der = (total_errors / total_ref_time) * 100.0 if total_ref_time > 0 else 0.0
        
        return {
            "der": der,
            "missed_speech": (missed_speech / total_ref_time) * 100.0 if total_ref_time > 0 else 0.0,
            "false_alarms": (false_alarms / total_ref_time) * 100.0 if total_ref_time > 0 else 0.0,
            "speaker_confusion": (speaker_confusion / total_ref_time) * 100.0 if total_ref_time > 0 else 0.0,
            "total_ref_time": total_ref_time
        }
    except Exception as e:
        print(f"[warn] DER calculation failed: {e}")
        return {
            "der": 0.0,
            "missed_speech": 0.0,
            "false_alarms": 0.0,
            "speaker_confusion": 0.0,
            "total_ref_time": 0.0
        }

# ---- Speaker Diarization with NeMo ----
def diarize_audio_nemo(wav: Path, num_speakers: Optional[int] = None) -> List[Dict]:
    """
    Perform speaker diarization using NVIDIA NeMo.
    Returns list of segments with 'start', 'end', 'speaker'.
    Requires NeMo toolkit to be fully installed.
    """
    try:
        # Test NeMo imports first
        try:
            import nemo
        except ImportError as e:
            raise ImportError(f"NeMo base package not found: {e}")
        
        try:
            from nemo.collections.asr.models.msdd_models import NeuralDiarizer
        except ImportError as e:
            raise ImportError(f"NeMo diarization models not available: {e}. Make sure nemo_toolkit[all] is fully installed.")
        
        try:
            from omegaconf import OmegaConf
        except ImportError as e:
            raise ImportError(f"OmegaConf not found: {e}. Install with: pip install omegaconf")
        
        print("[diarization] Initializing NeMo speaker diarization...")
        
        # Force GPU for diarization - skip if not available
        if not torch.cuda.is_available():
            print("[diarization] CUDA not available, skipping diarization")
            return []
        
        device = "cuda"
        torch.cuda.empty_cache()  # Clear GPU memory before diarization
        diarizer = NeuralDiarizer(cfg=OmegaConf.create({
            'model': {
                'diarizer': {
                    'device': device,
                    'speaker_embeddings': {
                        'model_path': 'titanet_large',
                        'parameters': {
                            'window_length_in_sec': 1.5,
                            'shift_length_in_sec': 0.75,
                            'multiscale_weights': None,
                            'save_embeddings': False
                        }
                    },
                    'clustering': {
                        'parameters': {
                            'oracle_num_speakers': num_speakers,
                            'max_num_speakers': num_speakers or 8,
                            'enhanced_count_thres': 40,
                            'max_rp_threshold': 0.25,
                            'sparse_search_volume': 30
                        }
                    },
                    'vad': {
                        'model_path': 'vad_multilingual_marblenet',
                        'parameters': {
                            'onset': 0.8,
                            'offset': 0.6,
                            'pad_onset': 0.05,
                            'pad_offset': -0.05,
                            'min_duration_on': 0.2,
                            'min_duration_off': 0.2
                        }
                    }
                }
            }
        }))
        print(f"[diarization] Forced to GPU: {device}")
        print(f"[diarization] GPU memory available: {torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)} bytes")
        
        print("[diarization] Running diarization...")
        diarizer.diarize()
        
        # Extract diarization results
        segments = []
        for segment in diarizer._diarizer.get_segments():
            segments.append({
                "start": float(segment.get("start", 0)),
                "end": float(segment.get("end", 0)),
                "speaker": str(segment.get("label", "SPEAKER_00"))
            })

        print(f"[diarization] Detected {len(segments)} raw diarization segments")
        uniq = sorted(set(s["speaker"] for s in segments))
        print(f"[diarization] Unique speaker labels from NeMo: {uniq}")
        
        print(f"[diarization] Detected {len(set(s['speaker'] for s in segments))} speakers")
        return segments
        
    except ImportError as e:
        error_msg = str(e)
        print(f"[error] NeMo not installed for diarization: {error_msg}")
        print("[info] Install NeMo with: pip install nemo_toolkit[all]")
        print("[warn] Speaker diarization will be skipped (NeMo required)")
        return []
    except Exception as e:
        print(f"[error] NeMo diarization failed: {e}")
        print("[warn] Speaker diarization will be skipped")
        import traceback
        traceback.print_exc()
        return []


# ---- ASR model caching ----
def get_asr_model():
    """
    Load NeMo ASR model once and reuse it.
    """
    global ASR_MODEL, ASR_DEVICE

    # Import once at top-level of function so ASRModel is always defined
    try:
        from nemo.collections.asr.models import ASRModel
    except ImportError as e:
        raise ImportError(f"NeMo ASR models not available: {e}")

    if ASR_MODEL is not None and ASR_DEVICE is not None:
        return ASR_MODEL, ASR_DEVICE
        
    print("[init] Loading NVIDIA NeMo ASR model once...")
    model_names = [
        "nvidia/stt_en_conformer_ctc_small",
        "nvidia/stt_en_conformer_ctc_medium",
    ]
    
    asr_model = None
    last_err = None
    for model_name in model_names:
        try:
            print(f"[init] Trying model: {model_name}")
            asr_model = ASRModel.from_pretrained(model_name)
            print(f"[init] ✓ Loaded model: {model_name}")
            break
        except Exception as e:
            print(f"[warn] Failed to load {model_name}: {e}")
            last_err = e
    
    if asr_model is None:
        raise RuntimeError(f"Could not load any NeMo ASR model: {last_err}")
        
    # Enable word timestamps for CTC decoding
    try:
        from omegaconf import OmegaConf

        decoding_cfg = asr_model.cfg.decoding

        # Make sure we have a mutable copy
        decoding_cfg = OmegaConf.create(decoding_cfg)

        # Handle both variants depending on model config
        if "greedy" in decoding_cfg:
            # Classic CTC greedy config
            if "word_timestamps" in decoding_cfg.greedy:
                decoding_cfg.greedy.word_timestamps = True
            else:
                decoding_cfg.greedy["word_timestamps"] = True

        if "preserve_alignments" in decoding_cfg:
            decoding_cfg.preserve_alignments = True
        else:
            decoding_cfg["preserve_alignments"] = True

        asr_model.change_decoding_strategy(decoding_cfg)
        print("[init] Enabled word_timestamps in decoding config")
    except Exception as e:
        print(f"[init] Could not enable word timestamps: {e}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for NeMo ASR but not detected")
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    print(f"[init] Using CUDA device: {torch.cuda.get_device_name(0)}")

    asr_model = asr_model.to(device)
    asr_model.eval()
    print(f"[init] Model device: {next(asr_model.parameters()).device}")
    print("[init] Model ready")

    ASR_MODEL = asr_model
    ASR_DEVICE = device
    return ASR_MODEL, ASR_DEVICE


def get_speaker_model():
    """
    Load Titanet speaker model once and reuse it.
    """
    global SPEAKER_MODEL
    if SPEAKER_MODEL is not None:
        return SPEAKER_MODEL

    # CRITICAL: Create nv_one_logger stub BEFORE importing NeMo
    # This MUST happen before ANY NeMo imports
    # NeMo requires this module but it's not always available
    try:
        import sys
        import types
        
        # Create nv_one_logger module structure if it doesn't exist
        if "nv_one_logger" not in sys.modules:
            nv_one_logger = types.ModuleType("nv_one_logger")
            nv_one_logger.__path__ = []  # Make it a package
            sys.modules["nv_one_logger"] = nv_one_logger
            
            # Create api submodule
            api = types.ModuleType("nv_one_logger.api")
            api.__path__ = []  # Make it a package
            sys.modules["nv_one_logger.api"] = api
            
            # Create config submodule
            config = types.ModuleType("nv_one_logger.api.config")
            sys.modules["nv_one_logger.api.config"] = config
            
            # Create OneLoggerConfig class
            class OneLoggerConfig:
                def __init__(self, *args, **kwargs):
                    pass
            config.OneLoggerConfig = OneLoggerConfig
            
            # Create training_telemetry submodule
            training_telemetry = types.ModuleType("nv_one_logger.training_telemetry")
            training_telemetry.__path__ = []  # Make it a package
            sys.modules["nv_one_logger.training_telemetry"] = training_telemetry
            
            training_telemetry_api = types.ModuleType("nv_one_logger.training_telemetry.api")
            training_telemetry_api.__path__ = []  # Make it a package
            sys.modules["nv_one_logger.training_telemetry.api"] = training_telemetry_api
            
            training_telemetry_config = types.ModuleType("nv_one_logger.training_telemetry.api.config")
            sys.modules["nv_one_logger.training_telemetry.api.config"] = training_telemetry_config
            
            # Create TrainingTelemetryConfig class
            class TrainingTelemetryConfig:
                def __init__(self, *args, **kwargs):
                    pass
            training_telemetry_config.TrainingTelemetryConfig = TrainingTelemetryConfig
            
            # Create callbacks submodule (needed by one_logger_callback)
            callbacks = types.ModuleType("nv_one_logger.training_telemetry.api.callbacks")
            sys.modules["nv_one_logger.training_telemetry.api.callbacks"] = callbacks
            
            # Create on_app_start function stub
            def on_app_start(*args, **kwargs):
                pass
            callbacks.on_app_start = on_app_start
            
            # Create training_telemetry_provider submodule (needed by one_logger_callback)
            training_telemetry_provider = types.ModuleType("nv_one_logger.training_telemetry.api.training_telemetry_provider")
            sys.modules["nv_one_logger.training_telemetry.api.training_telemetry_provider"] = training_telemetry_provider
            
            # Create TrainingTelemetryProvider class stub
            class TrainingTelemetryProvider:
                def __init__(self, *args, **kwargs):
                    pass
            training_telemetry_provider.TrainingTelemetryProvider = TrainingTelemetryProvider
            
            print("[spk] Created nv_one_logger stub module")
    except Exception as e:
        print(f"[spk] Warning: Could not create nv_one_logger stub: {e}")

    # Check if torchaudio is available first (before NeMo import)
    # This helps catch torchaudio issues early
    try:
        import torchaudio
        print(f"[spk] OK torchaudio version: {torchaudio.__version__}")
    except ImportError as e:
        print(f"[spk] ERROR: torchaudio not available: {e}")
        print("[spk] Try installing: pip install torchaudio")
        raise ImportError(f"torchaudio required for Titanet: {e}")
    except (OSError, Exception) as e:
        error_msg = str(e)
        if "libtorchaudio" in error_msg or ".pyd" in error_msg or "Could not load this library" in error_msg:
            print(f"[spk] ERROR: torchaudio library loading error: {e}")
            print("[spk] This is a Windows-specific issue with torchaudio")
            print("[spk] Common solutions:")
            print("[spk]   1. Reinstall torchaudio: pip uninstall torchaudio && pip install torchaudio")
            print("[spk]   2. Install matching torch version: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118")
            print("[spk]   3. Install Visual C++ Redistributables from Microsoft")
            print("[spk]   4. Check that torch and torchaudio versions are compatible")
            raise ImportError(f"torchaudio library failed to load: {e}")
        raise

    print("[spk] Loading Titanet speaker model once...")
    
    # Import NeMo models directly (same style as get_asr_model which works)
    # NOTE: nv_one_logger stub was already created at top of file, so NeMo should import cleanly
    try:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        print("[spk] OK EncDecSpeakerLabelModel imported successfully")
    except ImportError as e:
        error_msg = str(e)
        print(f"[spk] ERROR: NeMo speaker model import failed: {error_msg}")
        import sys
        print(f"[spk] Python executable: {sys.executable}")
        # Try to help user debug
        try:
            import importlib.util
            nemo_spec = importlib.util.find_spec("nemo")
            if nemo_spec:
                print(f"[spk] NeMo found at: {nemo_spec.origin}")
            else:
                print(f"[spk] NeMo NOT found in Python path")
                print(f"[spk] Python path (first 3): {sys.path[:3]}")
        except Exception:
            pass
        raise ImportError(f"NeMo speaker models not available: {e}. Make sure nemo_toolkit is installed: pip install nemo_toolkit")
    except (OSError, Exception) as e:
        error_msg = str(e)
        # Check if this is a torchaudio loading error that occurred during NeMo import
        if "libtorchaudio" in error_msg or ".pyd" in error_msg or "Could not load this library" in error_msg:
            print(f"[spk] ERROR: torchaudio library loading error during NeMo import: {e}")
            print("[spk] This is a Windows-specific issue with torchaudio")
            print("[spk] Common solutions:")
            print("[spk]   1. Reinstall torchaudio: pip uninstall torchaudio && pip install torchaudio")
            print("[spk]   2. Install matching torch version: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118")
            print("[spk]   3. Install Visual C++ Redistributables from Microsoft")
            print("[spk]   4. Check that torch and torchaudio versions are compatible")
            raise ImportError(f"torchaudio library failed to load during NeMo import: {e}")
        raise
    
    try:
        spk_model = EncDecSpeakerLabelModel.from_pretrained("titanet_large")
        
        # Always use CPU with float8 quantization (as we always did)
        device = torch.device("cpu")
        spk_model = spk_model.to(device)
        
        # Apply float8 quantization for CPU (if available)
        try:
            if hasattr(spk_model, 'quantize'):
                spk_model = spk_model.quantize(dtype=torch.float8_e4m3fn)
                print(f"[spk] OK Titanet model loaded on CPU with float8 quantization")
            else:
                # Model doesn't support quantization, use as-is on CPU
                print(f"[spk] OK Titanet model loaded on CPU (quantization not available)")
                spk_model = spk_model.to(device)
        except Exception as e:
            print(f"[spk] WARNING: Could not apply float8 quantization: {e}")
            print(f"[spk] Using CPU without quantization")
            spk_model = spk_model.to(device)
        
        spk_model.eval()
        SPEAKER_MODEL = spk_model
        print("[spk] OK Titanet model ready for speaker diarization")
        return SPEAKER_MODEL
    except Exception as e:
        error_msg = str(e)
        if "TrainingTelemetryConfig" in error_msg:
            print(f"[spk] Error: TrainingTelemetryConfig import issue: {e}")
            print("[spk] Attempting to fix workaround and retry...")
            # Try to fix the workaround
            try:
                import sys
                if "nv_one_logger.training_telemetry.api.config" in sys.modules:
                    config_module = sys.modules["nv_one_logger.training_telemetry.api.config"]
                    class TrainingTelemetryConfig:
                        def __init__(self, *args, **kwargs):
                            pass
                    config_module.TrainingTelemetryConfig = TrainingTelemetryConfig
                    # Retry loading
                    spk_model = EncDecSpeakerLabelModel.from_pretrained("titanet_large")
                    
                    # Always use CPU with float8 quantization (as we always did)
                    device = torch.device("cpu")
                    spk_model = spk_model.to(device)
                    
                    # Apply float8 quantization for CPU (if available)
                    try:
                        if hasattr(spk_model, 'quantize'):
                            spk_model = spk_model.quantize(dtype=torch.float8_e4m3fn)
                            print(f"[spk] OK Titanet model loaded on CPU with float8 quantization (after fix)")
                        else:
                            print(f"[spk] OK Titanet model loaded on CPU (quantization not available)")
                            spk_model = spk_model.to(device)
                    except Exception as e:
                        print(f"[spk] WARNING: Could not apply float8 quantization: {e}")
                        print(f"[spk] Using CPU without quantization")
                        spk_model = spk_model.to(device)
                    
                    spk_model.eval()
                    SPEAKER_MODEL = spk_model
                    print("[spk] OK Titanet model loaded successfully after fix")
                    return SPEAKER_MODEL
            except Exception as e2:
                raise ImportError(f"NeMo speaker model failed to load even after workaround fix: {e2}")
        raise


# ---- transcribe with NeMo ASR ----
def transcribe_wav(wav: Path, lang="en", enable_diarization: bool = True, num_speakers: Optional[int] = None) -> List[Dict]:
    """
    Transcribe audio using NVIDIA NeMo ASR and optionally perform speaker diarization.
    Requires NeMo toolkit to be fully installed.
    """
    try:
        # Test NeMo imports first
        try:
            import nemo
        except ImportError as e:
            raise ImportError(f"NeMo base package not found: {e}")
        
        try:
            from nemo.collections.asr.models import ASRModel
        except ImportError as e:
            raise ImportError(f"NeMo ASR models not available: {e}. Make sure nemo_toolkit[all] is fully installed.")
        
        print("[init] Getting shared NeMo ASR model...")
        asr_model, device = get_asr_model()
        print("[init] Model ready. Transcribing...")
        
        try:
            transcript = asr_model.transcribe(
                [str(wav)],
                return_hypotheses=False,
                batch_size=1,
                num_workers=0,
            )
        except torch.cuda.OutOfMemoryError:
            print("[oom] CUDA out of memory, retrying on CPU with batch_size 1")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            device = torch.device("cpu")
            asr_model = asr_model.to(device)
            transcript = asr_model.transcribe(
                [str(wav)],
                return_hypotheses=False,
                batch_size=1,
                num_workers=0,
            )
        
        # Parse transcription results
        # NeMo returns list of transcriptions, get first one
        if isinstance(transcript, list) and len(transcript) > 0:
            if isinstance(transcript[0], dict):
                # If it's a dict with segments
                raw_segs = transcript[0].get("segments", [])
            else:
                # If it's just text, we need to get timestamps differently
                raw_segs = []
                # Try to get word timestamps if available
                try:
                    word_timestamps = asr_model.transcribe(
                        [str(wav)],
                        return_hypotheses=True,
                        num_workers=0,
                    )
                    if word_timestamps and len(word_timestamps) > 0:
                        # Process word-level timestamps
                        words = word_timestamps[0].words if hasattr(word_timestamps[0], 'words') else []
                        # Group words into segments
                        current_seg = {"start": 0.0, "end": 0.0, "text": ""}
                        for word in words:
                            word_start = getattr(word, 'start', 0.0)
                            word_end = getattr(word, 'end', word_start + 0.5)
                            word_text = getattr(word, 'word', str(word))
                            
                            if not current_seg["text"]:
                                current_seg["start"] = word_start
                            
                            current_seg["text"] += word_text + " "
                            current_seg["end"] = word_end
                            
                            # Split on sentence boundaries
                            if word_text.strip().endswith(('.', '!', '?')):
                                raw_segs.append(current_seg.copy())
                                current_seg = {"start": word_end, "end": word_end, "text": ""}
                        
                        if current_seg["text"]:
                            raw_segs.append(current_seg)
                except:
                    # Fallback: create single segment
                    text = str(transcript[0]) if transcript else ""
                    raw_segs = [{"start": 0.0, "end": 60.0, "text": text}]
        else:
            # Fallback
            text = str(transcript[0]) if transcript else ""
            raw_segs = [{"start": 0.0, "end": 60.0, "text": text}]
        
        # Filter and clean segments
        filtered_segs = []
        seen_segments = set() if SENTENCE_DEDUP_ENABLED else None
        last_seg = None
        
        for s in raw_segs:
            text = (s.get("text", "") or str(s)).strip()
            if not text:
                continue
            
            text = restore_punctuation(text)
            try:
                text = text.encode('utf-8', errors='ignore').decode('utf-8')
            except:
                continue
            text = re.sub(r'\s+', ' ', text)
            
            if REMOVE_REPEATED_WORDS_ENABLED:
                text = remove_repeated_words(text)
            
            start = float(s.get("start", s.get("start_time", 0.0)))
            end = float(s.get("end", s.get("end_time", start + 1.0)))
            
            if end <= start or (end - start) > 300:
                continue
            
            if SENTENCE_DEDUP_ENABLED:
                # Only remove real model duplicates
                seg_key = (text.lower(), round(start, 2), round(end, 2))
            if seg_key in seen_segments:
                continue
                seen_segments.add(seg_key)
            
                # exact same text right after each other with strongly overlapping time
            if last_seg and text == last_seg.get("text", ""):
                    prev_start = last_seg.get("start_time", 0.0)
                    prev_end = last_seg.get("end_time", 0.0)
                    overlap = min(end, prev_end) - max(start, prev_start)
                    if overlap > 0 and overlap / max(1e-3, end - start) > 0.8:
                        continue
            
            filtered_segs.append({
                "start_time": start,
                "end_time": end,
                "text": text
            })
            last_seg = filtered_segs[-1]
        
        print(f"[filter] Filtered {len(raw_segs)} raw segments to {len(filtered_segs)} unique segments")
        
        # Perform speaker diarization if enabled
        speaker_segments = []
        if enable_diarization:
            speaker_segments = diarize_audio_nemo(wav, num_speakers)
        
        # Split into sentences
        sentences = split_segments_into_sentences(filtered_segs)
        
        # Assign speakers to sentences
        if speaker_segments:
            print("[diarization] Assigning speakers to transcript segments...")
            for sent in sentences:
                sent_start = sent["start"]
                # Find matching speaker segment
                speaker = "SPEAKER_00"
                for spk_seg in speaker_segments:
                    if spk_seg["start"] <= sent_start < spk_seg["end"]:
                        speaker = spk_seg["speaker"]
                        break
                sent["speaker"] = speaker
        else:
            # Default: no speaker labels
            for sent in sentences:
                sent["speaker"] = "SPEAKER_00"
        
        print(f"[split] Split into {len(sentences)} sentences")
        if speaker_segments:
            unique_speakers = len(set(s.get("speaker", "SPEAKER_00") for s in sentences))
            print(f"[diarization] Assigned {unique_speakers} unique speakers to segments")
        
        return sentences
        
    except ImportError as e:
        error_msg = str(e)
        print(f"[error] NeMo not installed or missing dependencies: {error_msg}")
        print("[info] Install NeMo with: pip install nemo_toolkit[all]")
        
        # Check for specific missing dependencies
        if "cloudpickle" in error_msg.lower():
            print("[info] Missing cloudpickle. Install with: pip install cloudpickle")
        if "nv_one_logger" in error_msg.lower() or "nvonelogger" in error_msg.lower():
            print("[info] Missing nv_one_logger. This is an internal NeMo dependency.")
            print("[info] Try: pip install --upgrade nemo_toolkit[all]")
        
        print("[error] NeMo is required for transcription. Please install it before continuing.")
        raise RuntimeError(f"NeMo not available: {error_msg}. Install with: pip install nemo_toolkit[all]")
        
    except Exception as e:
        print(f"[error] NeMo transcription failed: {e}")
        import traceback
        traceback.print_exc()
        print("[error] NeMo transcription is required. Please check your NeMo installation.")
        raise

def transcribe_long_wav(
    wav: Path,
    lang="en",
    chunk_len=None,
    overlap=5.0,
    enable_diarization=True,
    num_speakers=None
) -> List[Dict]:
    """
    Transcribe long audio using VAD-based pre-segmentation for natural utterance boundaries.
    
    Pipeline:
    1. VAD-based silence detection → natural speech segments
    2. Extract word timestamps per chunk
    3. Per-word speaker diarization via Titanet embeddings
    4. Build segments from word labels
    
    Args:
        chunk_len: Chunk size in seconds. If None, automatically determined based on audio duration.
    """
    print(f"[chunked] Starting VAD-based transcription")

    # Initialize language info list for multilingual mode
    if lang == "nl,en" or lang == "en,nl" or lang == "multilingual":
        transcribe_long_wav._lang_info_list = []

    duration = get_audio_duration(wav)
    if duration <= 0:
        print("[error] Could not determine audio duration")
        return []

    print(f"[chunked] Audio duration: {duration:.1f} seconds")
    
    # Dynamic chunk size: balance between speed and accuracy + less missing dialogue
    if chunk_len is None:
        if duration < 30:
            chunk_len = 3.0   # Very short audio: 3s chunks
        elif duration < 120:
            chunk_len = 4.0   # Short audio: 4s chunks (slightly smaller for better context)
        else:
            chunk_len = 6.0   # Long audio: 6s chunks (slightly smaller for better context)
    
    # Adjust overlap based on chunk size (35% overlap to avoid missing words)
    if overlap is None or overlap == 5.0:
        overlap = max(1.0, chunk_len * 0.35)  # 35% overlap, min 1.0s (more overlap)
    overlap = min(overlap, chunk_len * 0.45)  # Max 45% overlap (more overlap)
    
    print(f"[chunked] Using chunk size: {chunk_len:.1f}s, overlap: {overlap:.1f}s")

    # STEP 1: VAD-based pre-segmentation on natural pauses
    speech_segments = detect_speech_segments(wav, min_silence_len=VAD_MIN_SILENCE_LEN, silence_thresh=VAD_SILENCE_THRESH)
    
    if not speech_segments:
        print("[vad] No speech segments detected, falling back to time-based chunking")
        speech_segments = [{"start": 0.0, "end": duration, "type": "speech"}]

    # STEP 2: Extract words with timestamps per chunk
    all_words: List[Dict] = []
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        
        for seg_idx, segment in enumerate(speech_segments):
            seg_start = float(segment["start"])
            seg_end = float(segment["end"])
            seg_duration = seg_end - seg_start
            
            if seg_duration < 0.1:  # Skip only very short segments (< 0.1s)
                continue
                
            print(f"[vad] Processing speech segment {seg_idx+1}/{len(speech_segments)}: {seg_start:.1f}s - {seg_end:.1f}s ({seg_duration:.1f}s)")
            
            # If segment is too long, split it further by time
            if seg_duration <= chunk_len:
                # Direct woord timestamps extracten
                segment_file = tmp_path / f"speech_seg_{seg_idx:03d}.wav"
                try:
                    make_audio_chunk(wav, seg_start, seg_end, segment_file)
                    
                    # Use Whisper if available, otherwise fallback to NeMo
                    if WHISPER_AVAILABLE:
                            words, lang_info = extract_whisper_words(segment_file, language=lang)
                            if lang_info:
                                # Store language info for later total weight calculation
                                if not hasattr(transcribe_long_wav, '_lang_info_list'):
                                    transcribe_long_wav._lang_info_list = []
                                transcribe_long_wav._lang_info_list.append(lang_info)
                    else:
                        words = extract_words_with_timestamps(segment_file)
                        lang_info = None
                    
                    # Offset timestamps to absolute time
                    for w in words:
                        w["start"] += seg_start
                        w["end"] += seg_start
                    
                    all_words.extend(words)
                    print(f"[vad] Speech segment {seg_idx+1}: {len(words)} words")
                    
                except Exception as e:
                    print(f"[error] Failed to process speech segment {seg_idx+1}: {e}")
                    continue
            else:
                # Segment is too long, split by time within this speech segment
                cur = seg_start
                chunk_count = 0
                while cur < seg_end:
                    chunk_start = cur
                    chunk_end = min(cur + chunk_len, seg_end)
                    chunk_count += 1
                    
                    print(f"[vad] Processing sub-chunk {chunk_count} of segment {seg_idx+1}: {chunk_start:.1f}s - {chunk_end:.1f}s")
                    
                    chunk_file = tmp_path / f"speech_seg_{seg_idx:03d}_chunk_{chunk_count:03d}.wav"
                    try:
                        make_audio_chunk(wav, chunk_start, chunk_end, chunk_file)
                        
                        # Use Whisper if available, otherwise fallback to NeMo
                        if WHISPER_AVAILABLE:
                                words, lang_info = extract_whisper_words(chunk_file, language=lang)
                                if lang_info:
                                    # Store language info for later total weight calculation
                                    if not hasattr(transcribe_long_wav, '_lang_info_list'):
                                        transcribe_long_wav._lang_info_list = []
                                    transcribe_long_wav._lang_info_list.append(lang_info)
                        else:
                            words = extract_words_with_timestamps(chunk_file)
                            lang_info = None
                        
                        # Offset timestamps to absolute time
                        for w in words:
                            w["start"] += chunk_start
                            w["end"] += chunk_start
                        
                        all_words.extend(words)
                        print(f"[vad] Sub-chunk {chunk_count}: {len(words)} words")
                        
                    except Exception as e:
                        print(f"[error] Failed to process sub-chunk {chunk_count}: {e}")
                        continue
                    
                    cur += (chunk_len - overlap)

        all_words.sort(key=lambda x: x["start"])
        print(f"[wordlevel] Total words collected: {len(all_words)}")
        
        # Deduplication: remove overlapping/duplicate words
        if all_words:
            deduplicated_words = []
            seen = set()
            for w in all_words:
                w_text = w.get("text", "").strip().lower()
                w_start = round(float(w.get("start", 0)), 2)  # Round to 0.01s
                w_end = round(float(w.get("end", 0)), 2)
                
                # Key: (text, rounded_start) to find duplicates
                key = (w_text, w_start)
                if key in seen:
                    continue
                
                # Check overlap with previous words
                if deduplicated_words:
                    prev = deduplicated_words[-1]
                    prev_end = float(prev.get("end", 0))
                    overlap = min(w_end, prev_end) - max(w_start, float(prev.get("start", 0)))
                    if overlap > 0.1 and w_text == prev.get("text", "").strip().lower():
                        # Duplicate, skip
                        continue
                
                seen.add(key)
                deduplicated_words.append(w)
            
            dropped = len(all_words) - len(deduplicated_words)
            if dropped > 0:
                print(f"[wordlevel] Deduplicated: {len(all_words)} -> {len(deduplicated_words)} words (dropped {dropped} duplicates)")
            all_words = deduplicated_words
        
        # STEP 2.5: For multilingual mode, calculate total language weight and translate if needed
        if (lang == "nl,en" or lang == "en,nl" or lang == "multilingual") and hasattr(transcribe_long_wav, '_lang_info_list') and transcribe_long_wav._lang_info_list:
            from whisper_words import calculate_total_language_weight, translate_words_to_language
            
            lang_info_list = transcribe_long_wav._lang_info_list
            dominant_lang, total_weight = calculate_total_language_weight(lang_info_list)
            
            print(f"[translate] Total language weights calculated:")
            print(f"[translate]   Dominant language: {dominant_lang} (weight: {total_weight:.3f})")
            print(f"[translate]   Total segments analyzed: {len(lang_info_list)}")
            
            # English has priority - translate to English if dominant, otherwise to Dutch
            target_translation_lang = "en" if dominant_lang == "en" else "nl"
            
            # Only translate if words are not already in target language
            # Check if we need translation by looking at first few words
            needs_translation = False
            if all_words:
                # Quick check: if dominant is English but we have Dutch words, translate
                # Or if dominant is Dutch but we have English words, translate to Dutch
                # For now, always translate if multilingual mode
                needs_translation = True
            
            if needs_translation and target_translation_lang:
                print(f"[translate] Translating all words to {target_translation_lang}...")
                # Note: translate_words_to_language needs audio path, but we can use the original wav
                # For now, we'll use a simpler approach: re-transcribe with translate task
                # Actually, let's skip word-level translation and do it at segment level later
                print(f"[translate] Translation will be applied at segment level")
                transcribe_long_wav._target_translation_lang = target_translation_lang
            else:
                transcribe_long_wav._target_translation_lang = None
            
            # Clean up
            delattr(transcribe_long_wav, '_lang_info_list')

    # FALLBACK: If no word timestamps available, use normal ASR
    if not all_words:
        print("[fallback] No word timestamps available, using normal ASR transcription")
        if enable_diarization:
            print("[fallback] Running diarization + ASR sentence merge")
            return transcribe_wav(wav, lang=lang, enable_diarization=True, num_speakers=num_speakers)
        else:
            return transcribe_wav(wav, lang=lang, enable_diarization=False, num_speakers=None)

    # STEP 3: Run Titanet word-level speaker diarization on all collected words (at the end)
    if enable_diarization:
        print(f"[diarization] ========================================")
        print(f"[diarization] Running Titanet word-level speaker diarization")
        print(f"[diarization] ========================================")
        print(f"[diarization] Total words to process: {len(all_words)}")
        print(f"[diarization] Requested number of speakers: {num_speakers if num_speakers else 'Auto-detect'}")
        print(f"[diarization] This is the final step - computing embeddings for all words...")
        
        # Check device availability before starting
        if SPEAKER_MODEL is not None:
            model_device = next(SPEAKER_MODEL.parameters()).device
            if model_device.type == "cuda":
                print(f"[diarization] ✓ Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                print("[diarization] Using CPU mode for diarization")
        elif torch.cuda.is_available():
            print(f"[diarization] ✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("[diarization] Using CPU for diarization")
        
        words_with_speaker = compute_word_speakers(
            wav_path=wav,
            words=all_words,
            num_speakers=num_speakers,
        )
        
        if not words_with_speaker:
            print("[diarization] ✗✗✗ DIARIZATION FAILED ✗✗✗")
            print("[diarization] No words with speaker labels returned from compute_word_speakers")
            print("[diarization] This usually means:")
            print("[diarization]   1. Titanet model failed to load")
            print("[diarization]   2. CUDA/GPU not available")
            print("[diarization]   3. All word embeddings failed to compute")
            print("[diarization]   4. Clustering failed")
            print("[diarization] Falling back to single speaker (SPEAKER_00)")
            print("[diarization] Check the logs above for specific error messages")
            words_with_speaker = []
            for w in all_words:
                words_with_speaker.append({
                    "start": w["start"],
                    "end": w["end"],
                    "text": w["text"],
                    "speaker": "SPEAKER_00",
                    "speaker_conf": 0.0,
                })
        else:
            print(f"[diarization] ✓✓✓ DIARIZATION SUCCESS ✓✓✓")
            print(f"[diarization] Successfully got {len(words_with_speaker)} words with speaker labels")
        
        # STEP 4: Build segments from word labels (per speaker grouping)
        unique_word_speakers = sorted(set(w.get('speaker', 'SPEAKER_00') for w in words_with_speaker))
        speaker_counts = {}
        for w in words_with_speaker:
            spk = w.get('speaker', 'SPEAKER_00')
            speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
        num_speakers_detected = len(unique_word_speakers)
        
        # CRITICAL: Verify that we actually have the requested number of speakers
        if num_speakers is not None and num_speakers_detected < num_speakers:
            print(f"[diarization] ⚠ WARNING: Only {num_speakers_detected} speaker(s) detected but {num_speakers} were requested")
            print(f"[diarization] This indicates clustering may have failed or speakers are too similar")
            print(f"[diarization] Detected speakers: {unique_word_speakers}")
            print(f"[diarization] Word counts: {speaker_counts}")
        else:
            print(f"[diarization] ✓ Detected {num_speakers_detected} speaker(s) at word level: {unique_word_speakers}")
            print(f"[diarization] Word counts per speaker: {speaker_counts}")
        
        sentences = build_segments_from_word_labels(
            words_with_speaker,
            max_gap=MAX_GAP_BETWEEN_WORDS,
            max_dur=MAX_SEGMENT_DURATION,
            max_words=MAX_SEGMENT_WORDS,
        )
        print(f"[debug] Final segments before smoothing: {len(sentences)}")
        unique_speakers_before = sorted(set(s.get("speaker", "SPEAKER_00") for s in sentences))
        print(f"[debug] Unique speakers before smoothing: {unique_speakers_before}")
        
        # Smoothing: fix short speaker switches (A B A pattern)
        # Increased bridge duration to catch more short switches
        sentences = smooth_speaker_labels(sentences, max_bridge_duration=0.5)
        print(f"[debug] Final segments after smoothing: {len(sentences)}")
        unique_speakers_after = sorted(set(s.get("speaker", "SPEAKER_00") for s in sentences))
        print(f"[debug] Unique speakers after smoothing: {unique_speakers_after}")
        
        # FINAL VERIFICATION: Check actual speaker count in final segments
        final_speaker_count = len(unique_speakers_after)
        if num_speakers is not None and final_speaker_count < num_speakers:
            print(f"[diarization] ⚠⚠⚠ FINAL WARNING: Only {final_speaker_count} unique speaker(s) in final segments")
            print(f"[diarization] Requested: {num_speakers}, Actual: {final_speaker_count}")
            print(f"[diarization] Speakers found: {unique_speakers_after}")
            print(f"[diarization] This means Titanet clustering did not successfully separate all speakers")
        else:
            print(f"[diarization] ✓ Final speaker count: {final_speaker_count} (requested: {num_speakers if num_speakers else 'auto'})")
        
        # Enforce max duration/words for shorter sentences
        sentences = enforce_max_sentence_duration(sentences, max_dur=MAX_SENTENCE_DUR, max_words=MAX_SENTENCE_WORDS)
        
        # STEP 5: Split into proper sentences (on . ! ?) like the old workflow
        segments_for_split = []
        for s in sentences:
            segments_for_split.append({
                "start_time": s["start"],
                "end_time": s["end"],
                "text": s["text"],
                "speaker": s.get("speaker", "SPEAKER_00"),
                "speaker_conf": s.get("speaker_conf", 1.0),
            })
        
        # Split into sentences on punctuation
        split_sentences = split_segments_into_sentences(segments_for_split)
        
        # STEP 5.5: Apply translation if needed (for multilingual mode)
        # Note: Translation requires re-transcribing audio chunks, which is done per segment
        if hasattr(transcribe_long_wav, '_target_translation_lang') and transcribe_long_wav._target_translation_lang:
            target_lang = transcribe_long_wav._target_translation_lang
            print(f"[translate] Will translate {len(split_sentences)} segments to {target_lang}")
            print(f"[translate] Note: This requires re-transcribing audio chunks - may take additional time")
            
            try:
                from whisper_words import get_whisper_model
                model = get_whisper_model()
                
                translated_sentences = []
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    
                    for sent_idx, sent in enumerate(split_sentences):
                        text = sent.get("text", "").strip()
                        if not text:
                            translated_sentences.append(sent)
                            continue
                        
                        try:
                            # Extract audio chunk for this segment
                            sent_start = sent.get("start_time", sent.get("start", 0))
                            sent_end = sent.get("end_time", sent.get("end", sent_start + 1))
                            
                            chunk_file = tmp_path / f"translate_seg_{sent_idx:04d}.wav"
                            make_audio_chunk(wav, sent_start, sent_end, chunk_file)
                            
                            # Re-transcribe with translate task
                            segments, info = model.transcribe(
                                str(chunk_file),
                                task="translate",  # Translate to English
                                language=None,  # Auto-detect source
                                beam_size=3,
                                best_of=3,
                                temperature=0.0,
                                word_timestamps=False,  # Don't need word timestamps for translation
                            )
                            
                            # Get translated text
                            translated_text = ""
                            for seg in segments:
                                translated_text += seg.text + " "
                            translated_text = translated_text.strip()
                            
                            if translated_text:
                                # Update text but keep original timestamps
                                new_sent = sent.copy()
                                new_sent["text"] = translated_text
                                if "start_time" not in new_sent:
                                    new_sent["start_time"] = sent_start
                                if "end_time" not in new_sent:
                                    new_sent["end_time"] = sent_end
                                translated_sentences.append(new_sent)
                                
                                if sent_idx < 5:  # Log first 5 translations
                                    print(f"[translate] [{sent_idx+1}] '{text[:40]}...' -> '{translated_text[:40]}...'")
                            else:
                                print(f"[translate] Warning: Empty translation for segment {sent_idx+1}, keeping original")
                                translated_sentences.append(sent)
                                
                        except Exception as e:
                            print(f"[translate] Error translating segment {sent_idx+1}: {e}, keeping original")
                            translated_sentences.append(sent)
                
                split_sentences = translated_sentences
                print(f"[translate] ✓ Translation complete: {len(translated_sentences)} segments translated to {target_lang}")
                
                # Clean up
                delattr(transcribe_long_wav, '_target_translation_lang')
            except Exception as e:
                print(f"[translate] Error during translation: {e}, keeping original text")
                import traceback
                traceback.print_exc()
                if hasattr(transcribe_long_wav, '_target_translation_lang'):
                    delattr(transcribe_long_wav, '_target_translation_lang')
        
        # Restore speaker info from original segments
        for sent in split_sentences:
            sent_start = sent["start"]
            # Find matching speaker from original segments
            for orig_seg in segments_for_split:
                if orig_seg["start_time"] <= sent_start < orig_seg["end_time"]:
                    sent["speaker"] = orig_seg.get("speaker", "SPEAKER_00")
                    sent["speaker_conf"] = orig_seg.get("speaker_conf", 1.0)
                    break
            else:
                # Fallback if no match found
                sent["speaker"] = "SPEAKER_00"
                sent["speaker_conf"] = 1.0
        
        sentences = split_sentences
        print(f"[chunked] After sentence splitting: {len(sentences)} sentences")
        
        unique_speakers = len(set(s.get("speaker", "SPEAKER_00") for s in sentences))
        speaker_list = sorted(set(s.get("speaker", "SPEAKER_00") for s in sentences))
        print(f"\n[diarization] ✓✓✓ SPEAKER DIARIZATION COMPLETE ✓✓✓")
        print(f"[diarization] Detected {unique_speakers} speaker(s): {speaker_list}")
        print(f"[diarization] Total segments: {len(sentences)} sentences")
    else:
        # No diarization: build sentences from words without speaker info
        print(f"[chunked] Building sentences from {len(all_words)} words (no diarization)...")
        sentences = []
        cur_words = []
        cur_start = None
        cur_end = None
        
        for w in all_words:
            w_start = float(w["start"])
            w_end = float(w["end"])
            w_text = w.get("text", "").strip()
            
            if not w_text:
                continue
            
            if cur_start is None:
                cur_start = w_start
                cur_end = w_end
                cur_words = [w_text]
            else:
                gap = w_start - cur_end
                if gap > 0.5:  # Gap > 0.5s = nieuwe zin
                    if cur_words:
                        sentences.append({
                            "start": cur_start,
                            "end": cur_end,
                            "text": " ".join(cur_words),
                            "speaker": "SPEAKER_00",
                            "speaker_conf": 0.0,
                        })
                    cur_start = w_start
                    cur_end = w_end
                    cur_words = [w_text]
                else:
                    cur_words.append(w_text)
                    cur_end = w_end
        
        # Last sentence
        if cur_words:
            sentences.append({
                "start": cur_start,
                "end": cur_end,
                "text": " ".join(cur_words),
                "speaker": "SPEAKER_00",
                "speaker_conf": 0.0,
            })
        
        # Split into proper sentences
        segments_for_split = []
        for s in sentences:
            segments_for_split.append({
                "start_time": s["start"],
                "end_time": s["end"],
                "text": s["text"],
            })
        
        sentences = split_segments_into_sentences(segments_for_split)
        for sent in sentences:
            sent["speaker"] = "SPEAKER_00"
            sent["speaker_conf"] = 0.0
    
    print(f"[chunked] Final transcription: {len(sentences)} sentences")
    
    # Post-processing
    if FIX_OVERLAP_ENABLED:
        sentences = fix_overlapping_sentences(sentences)
        print(f"[chunked] After fixing overlapping sentences: {len(sentences)} sentences")
    else:
        print("[chunked] fix_overlapping_sentences disabled")

    # Debug: check total text length
    total_chars = sum(len(s.get("text", "")) for s in sentences)
    total_dur = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in sentences)
    min_start = min((float(s["start"]) for s in sentences), default=0.0)
    max_end = max((float(s["end"]) for s in sentences), default=0.0)

    print(f"[debug] Total characters in final transcript: {total_chars}")
    print(f"[debug] Earliest start: {min_start:.1f}s  latest end: {max_end:.1f}s")
    print(f"[debug] Total covered time (sum of segment durations): {total_dur:.1f}s")

    if MERGE_SAME_SPEAKER:
        sentences = merge_consecutive_same_speaker(sentences, max_gap=MERGE_MAX_GAP)
        print(f"[chunked] After merging consecutive same speaker: {len(sentences)} sentences")
    else:
        print("[chunked] merge_consecutive_same_speaker disabled")

    return sentences

# ---- main processing ----
def process_item(item: str, num_speakers: Optional[int] = None):
    """
    Process a single audio/video file or URL.
    """
    print(f"[process_item] Starting processing for: {item}")
    print(f"[process_item] num_speakers: {num_speakers}")
    
    # Trim whitespace to handle URLs with leading/trailing spaces
    item = item.strip()
    
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            if item.startswith("http://") or item.startswith("https://"):
                audio = download_youtube_audio(item, tmp)  # mp3
                stem = audio.stem
            else:
                p = Path(item).expanduser().resolve()
                if not p.exists():
                        print(f"[!] Not found: {item}")
                        return
                if p.suffix.lower() in {".mp3", ".m4a", ".wav", ".flac"}:
                    audio = p
                    stem = p.stem
                elif p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
                    # video -> extract audio only first
                    audio = tmp / (p.stem + ".mp3")
                    print(f"[extract] extracting audio from {p.name} -> {audio.name}")
                    cmd = ["ffmpeg", "-y", "-i", str(p), "-vn", "-acodec", "libmp3lame", "-q:a", "2", str(audio)]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    stem = p.stem
                else:
                    print(f"[!] Unknown file type: {p.suffix}")
                    return

            # First convert to basic WAV
            wav_temp = tmp / f"{stem}.temp.wav"
            print(f"[norm] {audio.name} -> {wav_temp.name}")
            to_wav_16k_mono(audio, wav_temp)
            
            # Then enhance audio for better transcription
            wav = tmp / f"{stem}.16kmono.wav"
            print(f"[enhance] Enhancing audio for better transcription...")
            enhance_audio(wav_temp, wav)
            
            print(f"[process_item] Audio prepared, starting transcription...")

            # Use chunked transcription for long audio to avoid OOM
            # Enable diarization if num_speakers is specified (None = auto-detect, also enable diarization)
            # Note: transcribe_long_wav supports auto-detect when num_speakers=None
            enable_diar = True  # Always enable diarization - it will auto-detect if num_speakers is None
            print(f"[process_item] Diarization enabled: {enable_diar}, num_speakers: {num_speakers if num_speakers else 'Auto-detect'}")
            
            sentences = transcribe_long_wav(
                wav,
                lang="en",
                chunk_len=None,  # None = automatically determined based on audio duration
                overlap=5.0,
                enable_diarization=enable_diar,
                num_speakers=num_speakers  # None for auto-detect, otherwise fixed value
            )
            
            print(f"[process_item] Transcription complete, got {len(sentences)} sentences")
            
            if not sentences:
                print("[!] WARNING: No sentences generated! Check logs above for errors.")
                return
            
            base = Path(stem)

            print(f"[process_item] Writing output files...")
            write_txt(base, sentences)
            write_json(base, sentences)
            write_srt(base, sentences)
            write_vtt(base, sentences)
            write_csv(base, sentences)  # CSV for manual checking

            print(f"[done] Output written to '{OUT_DIR}/' as:")
            print(f"       - {base}.txt  (per sentence with timestamp)")
            print(f"       - {base}.json")
            print(f"       - {base}.srt")
            print(f"       - {base}.vtt")
            print(f"[done] Manual check CSV written to '{MANUAL_CHECK_DIR}/{base}.csv'")
    except Exception as e:
        print(f"[!] Error in process_item: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    # simpele parse
    args = sys.argv[1:]
    num_speakers = None
    clean_args = []
    i = 0
    while i < len(args):
        if args[i] == "--speakers" and i + 1 < len(args):
            try:
                num_speakers = int(args[i + 1])
            except ValueError:
                print(f"[warn] Invalid value for --speakers: {args[i+1]}")
            i += 2
        else:
            clean_args.append(args[i])
            i += 1
    
    # If no file/URL provided, ask interactively
    if not clean_args:
        print("No file or URL provided.")
        user_input = input("Enter file path or YouTube URL (or press Enter to exit): ").strip()
        if not user_input:
            print("Exiting.")
            sys.exit(0)
        clean_args = [user_input]
    
    # If num_speakers not provided via --speakers, ask interactively
    if num_speakers is None:
        print("\nSpeaker diarization: How many speakers are in this audio/video?")
        print("  - Enter a number (e.g., 2) to enable speaker diarization with that many speakers")
        print("  - Press Enter to skip speaker diarization (auto-detect or single speaker)")
        user_input = input("Number of speakers: ").strip()
        if user_input:
            try:
                num_speakers = int(user_input)
                if num_speakers < 1:
                    print(f"[warn] Invalid number of speakers: {num_speakers}, disabling diarization")
                    num_speakers = None
                else:
                    print(f"[info] Speaker diarization enabled for {num_speakers} speaker(s)")
            except ValueError:
                print(f"[warn] Invalid input '{user_input}', disabling diarization")
                num_speakers = None
        else:
            print("[info] Speaker diarization disabled (auto-detect)")
    
    for arg in clean_args:
        try:
            print(f"[+] Processing: {arg}")
            process_item(arg, num_speakers=num_speakers)
            print(f"[+] Successfully completed: {arg}")
        except subprocess.CalledProcessError as e:
            print(f"[!] External tool failed (code {e.returncode}): {e}")
            import traceback
            traceback.print_exc()
        except KeyboardInterrupt:
            print("\n[!] Interrupted by user")
            sys.exit(1)
        except Exception as e:
            print(f"[!] Error processing {arg}: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
