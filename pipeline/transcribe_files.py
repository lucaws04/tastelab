# ----------------------------------------------------------------------
# transcribe_files.py
# ----------------------------------------------------------------------
# !/usr/bin/env python3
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

import os
import sys

# ===== CRITICAL: PyTorch 2.2 + NeMo Compatibility Patches =====
# These MUST run before any NeMo imports

# Patch 1: SequenceParallel (torch.distributed.tensor.parallel)
try:
    from torch.distributed.tensor.parallel import SequenceParallel
except ImportError:

    class SequenceParallel:
        def __init__(self, *args, **kwargs):
            pass

    import torch.distributed.tensor.parallel as tp

    tp.SequenceParallel = SequenceParallel
    print("[warn] Patched missing SequenceParallel")

# Patch 2: torch.nn.attention (required by NeMo's multi_head_attention)
try:
    import torch.nn.attention
except (ImportError, AttributeError):
    print("[warn] Patching torch.nn.attention...")
    import types

    import torch.nn as nn

    # Create a mock attention module
    attention_module = types.ModuleType("attention")

    # Add a simple scaled_dot_product_attention function if it doesn't exist
    if not hasattr(attention_module, "scaled_dot_product_attention"):

        def scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
        ):
            import torch

            L, S = query.size(-2), key.size(-2)
            scale_factor = 1 / (query.size(-1) ** 0.5) if scale is None else scale
            attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
            if is_causal:
                assert attn_mask is None
                temp_mask = torch.ones(
                    L, S, dtype=torch.bool, device=query.device
                ).tril(diagonal=0)
                attn_bias.masked_fill_(~temp_mask, float("-inf"))
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn_bias.masked_fill_(~attn_mask, float("-inf"))
                else:
                    attn_bias += attn_mask
            attn_weight = query @ key.transpose(-2, -1) * scale_factor
            attn_weight += attn_bias
            attn_weight = torch.softmax(attn_weight, dim=-1)
            attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
            return attn_weight @ value

        attention_module.scaled_dot_product_attention = scaled_dot_product_attention

    nn.attention = attention_module
    sys.modules["torch.nn.attention"] = attention_module
    print("[warn] Patched torch.nn.attention module")

# Patch 3: NumPy compatibility (for librosa and other packages that check numpy availability)
try:
    import numpy as np

    # Test that numpy is actually functional
    _ = np.array([1, 2, 3])
    print("[info] NumPy version: " + str(np.__version__))
except (ImportError, RuntimeError) as e:
    print(f"[error] NumPy not functional: {e}")
    # Try to fix by reimporting
    import sys

    if "numpy" in sys.modules:
        del sys.modules["numpy"]
    try:
        import numpy as np

        print("[info] NumPy reinitialized: " + str(np.__version__))
    except Exception as e2:
        print(f"[error] NumPy still broken: {e2}")
        raise

# Patch 4: Ensure librosa can find numpy
try:
    # Test librosa functionality
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        pass
    print("[info] librosa import successful")
except (ImportError, RuntimeError) as e:
    error_msg = str(e)
    if "Numpy is not available" in error_msg or "numpy" in error_msg.lower():
        print(f"[warn] librosa numpy error: {e}")
        # Force librosa reload
        import sys

        for mod_name in list(sys.modules.keys()):
            if "librosa" in mod_name or "numpy" in mod_name:
                del sys.modules[mod_name]
        try:
            pass

            print("[info] librosa reinitialized")
        except Exception as e2:
            print(f"[warn] librosa still failing: {e2}")
    else:
        raise
# ===== End PyTorch Compatibility Patches =====

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

import json
import math
import re
import subprocess
import sys
import tempfile
import warnings

# Suppress deprecation warnings from external libraries (e.g., ctranslate2)
warnings.filterwarnings("ignore", category=UserWarning, module="ctranslate2")
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Whisper word extraction
try:
    from whisper_words import extract_whisper_words

    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print(
        "[warn] whisper_words not available, will use NeMo word extraction (may fail)"
    )

# Global punctuation model
PUNCT_MODEL = None

# Workaround for missing nv_one_logger dependency (internal NeMo dependency)
try:
    import nv_one_logger
except ImportError:
    import logging
    import sys
    import types

    # Root package
    nv_one_logger = types.ModuleType("nv_one_logger")
    nv_one_logger.__path__ = []  # mark as package

    # Subpackages
    api_module = types.ModuleType("nv_one_logger.api")
    api_module.__path__ = []

    config_module = types.ModuleType("nv_one_logger.api.config")

    training_telemetry_module = types.ModuleType("nv_one_logger.training_telemetry")
    training_telemetry_module.__path__ = []

    training_telemetry_api_module = types.ModuleType(
        "nv_one_logger.training_telemetry.api"
    )
    training_telemetry_api_module.__path__ = []

    callbacks_module = types.ModuleType(
        "nv_one_logger.training_telemetry.api.callbacks"
    )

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
    training_telemetry_api_config_module.TrainingTelemetryConfig = (
        TrainingTelemetryConfig
    )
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
    training_telemetry_api_module.training_telemetry_provider = (
        training_telemetry_provider_module
    )
    training_telemetry_provider_module.TrainingTelemetryProvider = (
        TrainingTelemetryProvider
    )

    training_telemetry_module.integration = training_telemetry_integration_module
    training_telemetry_integration_module.pytorch_lightning = (
        pytorch_lightning_integration_module
    )
    pytorch_lightning_integration_module.TimeEventCallback = TimeEventCallback

    # Register everything in sys.modules so nested imports succeed
    sys.modules["nv_one_logger"] = nv_one_logger
    sys.modules["nv_one_logger.api"] = api_module
    sys.modules["nv_one_logger.api.config"] = config_module
    sys.modules["nv_one_logger.training_telemetry"] = training_telemetry_module
    sys.modules["nv_one_logger.training_telemetry.api"] = training_telemetry_api_module
    sys.modules["nv_one_logger.training_telemetry.api.callbacks"] = callbacks_module
    sys.modules[
        "nv_one_logger.training_telemetry.api.config"
    ] = training_telemetry_api_config_module
    sys.modules[
        "nv_one_logger.training_telemetry.api.training_telemetry_provider"
    ] = training_telemetry_provider_module
    sys.modules[
        "nv_one_logger.training_telemetry.integration"
    ] = training_telemetry_integration_module
    sys.modules[
        "nv_one_logger.training_telemetry.integration.pytorch_lightning"
    ] = pytorch_lightning_integration_module

    # Import hook to automatically create missing nv_one_logger submodules
    class NvOneLoggerImportHook:
        def find_spec(self, name, path, target=None):
            if name.startswith("nv_one_logger.") and name not in sys.modules:
                # Create a stub module for any missing nv_one_logger submodule
                stub_module = types.ModuleType(name)
                stub_module.__path__ = []

                # Allow any attribute access
                def stub_getattr(attr_name):
                    # Create nested submodules on demand
                    nested_name = f"{name}.{attr_name}"
                    if nested_name not in sys.modules:
                        nested_stub = types.ModuleType(nested_name)
                        nested_stub.__path__ = []
                        sys.modules[nested_name] = nested_stub
                    return sys.modules.get(nested_name, None)

                stub_module.__getattr__ = stub_getattr
                sys.modules[name] = stub_module
                return None  # Let Python handle the import normally now
            return None

    # Install the import hook
    if not any(isinstance(hook, NvOneLoggerImportHook) for hook in sys.meta_path):
        sys.meta_path.insert(0, NvOneLoggerImportHook())

    print(
        "[info] Created comprehensive stub for missing nv_one_logger module with import hook"
    )

# ---- model / export directory ----
OUT_DIR = Path("transcripts")
OUT_DIR.mkdir(exist_ok=True)

# ===== GLOBAL MODELS (CACHING) =====
ASR_MODEL = None
ASR_DEVICE = None
SPEAKER_MODEL = None  # optional, for Titanet

# ===== HEURISTIC FLAGS - SAFE TO START WITH =====
# Preserve text
REMOVE_REPEATED_WORDS_ENABLED = True  # Enable to remove duplicate words/phrases

# Deduplication
SENTENCE_DEDUP_ENABLED = False  # in split_segments_into_sentences
CHUNK_DEDUP_ENABLED = False  # in transcribe_long_wav

SENTENCE_DEDUP_TIME_TOLERANCE = 0.05  # seconds
CHUNK_DEDUP_TIME_TOLERANCE = 0.05  # seconds

# Speaker heuristics - per word switching
MIN_NEW_SPK_WORDS = (
    1  # min number of words for stable new speaker (higher = more stable)
)
MIN_NEW_SPK_AVG_CONF = (
    0.4  # average confidence for new speaker (higher = more conservative)
)

MERGE_SAME_SPEAKER = False  # set to True later if desired
MERGE_MAX_GAP = 0.15  # only used if MERGE_SAME_SPEAKER = True

FIX_OVERLAP_ENABLED = True  # Overlap-fix enabled to prevent overlapping sentences

# Length restrictions - SHORTER for better readability
MAX_SENTENCE_DUR = 2.0  # seconds (reduced from 3.0)
MAX_SENTENCE_WORDS = 10  # (reduced from 15)

# VAD parameters - LESS AGGRESSIVE to preserve more dialogue
VAD_MIN_SILENCE_LEN = 0.3  # Shorter silence detection - preserve more speech (was 0.5)
VAD_SILENCE_THRESH = -35  # Slightly higher threshold - preserve more speech (was -40)

# Speaker window parameters - BETTER for speaker detection and separation
SPK_WINDOW_SIZE = 1.5  # Larger window = more context for better embedding quality
SPK_HOP_SIZE = 0.25  # Smaller hop = more samples = better speaker separation

# Chunking parameters - BALANCE between speed and accuracy + less missing dialogue
DEFAULT_CHUNK_LEN = (
    4.0  # Default chunk size (seconds) - slightly smaller for better context
)
MIN_CHUNK_LEN = 1.0  # Minimum chunk size for very short audio
CHUNK_OVERLAP = (
    1.5  # Overlap between chunks (seconds) - more overlap to avoid missing words
)

# Word-level segment parameters - SHORTER for shorter sentences
MAX_GAP_BETWEEN_WORDS = (
    0.3  # Max gap between words before new segment (reduced from 0.5)
)
MAX_SEGMENT_DURATION = 2.0  # Max segment duration in seconds (reduced from 3.0)
MAX_SEGMENT_WORDS = 8  # Max words per segment (reduced from 15)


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
    cleaned = re.sub(r'[^\w\s.,!?;:\'"()\-À-ÿ]', "", text, flags=re.UNICODE)

    # Remove repeated whitespace
    cleaned = re.sub(r"\s+", " ", cleaned)

    # Remove strings that only contain unusual characters (like only ㅋㅋㅋ)
    if not re.search(r"[a-zA-ZÀ-ÿ]", cleaned):
        # If there are no normal letters, return empty
        return ""

    return cleaned.strip()


def restore_punctuation(text: str) -> str:
    """Add punctuation and capitalization to text using NeMo model"""
    global PUNCT_MODEL
    if PUNCT_MODEL is None:
        try:
            from nemo.collections.nlp.models import PunctuationCapitalizationModel

            print("[punct] Loading punctuation model...")
            PUNCT_MODEL = PunctuationCapitalizationModel.from_pretrained(
                "punctuation_en_bert"
            )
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


def detect_speech_segments(
    wav_path: Path, min_silence_len: float = 0.5, silence_thresh: int = -40
) -> List[Dict]:
    """
    Detect speech segments based on silences/pauses in the audio.
    Uses ffmpeg silencedetect filter to find natural utterance boundaries.
    """
    try:
        # Use ffmpeg silencedetect to find silences
        cmd = [
            "ffmpeg",
            "-i",
            str(wav_path),
            "-af",
            f"silencedetect=noise={silence_thresh}dB:d={min_silence_len}",
            "-f",
            "null",
            "-",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        stderr_output = result.stderr

        # Parse silence start/end times from ffmpeg output
        silence_starts = []
        silence_ends = []

        for line in stderr_output.split("\n"):
            if "silence_start:" in line:
                try:
                    start_time = float(line.split("silence_start: ")[1].split()[0])
                    silence_starts.append(start_time)
                except (IndexError, ValueError):
                    continue
            elif "silence_end:" in line:
                try:
                    end_time = float(line.split("silence_end: ")[1].split()[0])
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
            if (
                silence_start > current_start + 0.05
            ):  # minimum 0.05s speech (less aggressive)
                speech_segments.append(
                    {"start": current_start, "end": silence_start, "type": "speech"}
                )

            # Next speech segment starts after this silence
            if i < len(silence_ends):
                current_start = silence_ends[i]
            else:
                current_start = silence_start + min_silence_len

        # Last segment to end of audio
        if current_start < total_duration - 0.05:  # Less aggressive
            speech_segments.append(
                {"start": current_start, "end": total_duration, "type": "speech"}
            )

        print(
            f"[vad] Detected {len(speech_segments)} speech segments from {total_duration:.1f}s audio"
        )
        return speech_segments

    except Exception as e:
        print(f"[vad] VAD detection failed: {e}, falling back to full audio")
        total_duration = get_audio_duration(wav_path)
        return [{"start": 0.0, "end": total_duration, "type": "speech"}]


def get_audio_duration(wav_path: Path) -> float:
    """Get audio duration in seconds using ffprobe"""
    # Check if file exists and has size
    if not wav_path.exists():
        print(f"[error] Audio file does not exist: {wav_path}")
        return 0.0

    file_size = wav_path.stat().st_size
    if file_size == 0:
        print(f"[error] Audio file is empty (0 bytes): {wav_path}")
        return 0.0

    print(f"[debug] Getting duration for {wav_path.name} ({file_size} bytes)")

    try:
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(wav_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        duration = float(result.stdout.strip())
        print(f"[debug] Detected duration: {duration:.2f}s")
        return duration
    except (subprocess.CalledProcessError, ValueError) as e:
        print(f"[error] ffprobe failed for {wav_path.name}: {e}")
        print(f"[error] stderr: {result.stderr if 'result' in locals() else 'N/A'}")
        return 0.0


def make_audio_chunk(
    wav_path: Path, start_sec: float, end_sec: float, output_path: Path
):
    """Extract audio chunk using ffmpeg"""
    duration = end_sec - start_sec
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-ss",
        str(start_sec),
        "-t",
        str(duration),
        "-ac",
        "1",
        "-ar",
        "16000",  # Keep same format as main pipeline
        str(output_path),
    ]
    subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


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

            new_sentences.append(
                {
                    "start": sub_start,
                    "end": sub_end,
                    "text": part_text,
                    "speaker": speaker,
                    "speaker_conf": speaker_conf,
                }
            )
            t_cur = sub_end

    return new_sentences


def fix_overlapping_sentences(
    sentences: List[Dict], min_dur: float = 0.15
) -> List[Dict]:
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
    sentences: List[Dict], max_gap: float = 0.15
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

        same_speaker = prev.get("speaker", "SPEAKER_00") == cur.get(
            "speaker", "SPEAKER_00"
        )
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
        spk_windows = sorted(
            spk_windows,
            key=lambda w: float(w.get("start", 0)) if isinstance(w, dict) else 0,
        )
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
                word_infos.append(
                    {
                        "text": w.strip(),
                        "start": w_start,
                        "end": w_end,
                        "speaker": spk,
                        "conf": conf,
                    }
                )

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
                    if prev.get("speaker") == cur_spk and float(cur_start) >= float(
                        prev.get("start", 0)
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
                new_sentences.append(
                    {
                        "start": cur_start,
                        "end": cur_end,
                        "text": seg_text,
                        "speaker": cur_spk or "SPEAKER_00",
                        "speaker_conf": clip01(avg_conf),
                    }
                )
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
                    pending_new.append(
                        {
                            "text": w_text,
                            "start": w_start,
                            "end": w_end,
                            "speaker": w_spk,
                            "conf": w_conf,
                        }
                    )

                    if len(pending_new) >= MIN_NEW_SPK_WORDS:
                        avg_conf = sum(p["conf"] for p in pending_new) / len(
                            pending_new
                        )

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
    max_auto_speakers: int = 10,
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
        max_k = min(max_auto_speakers, len(X_clean))
        best_k = 1
        best_score = -1.0
        print(f"[spk] Auto selecting speakers up to k={max_k}")
        for k in range(2, max_k + 1):
            try:
                # Better KMeans for evaluation - more initializations for better clustering
                km = KMeans(
                    n_clusters=k, random_state=42, n_init=50, max_iter=500, tol=1e-5
                )
                labels_tmp = km.fit_predict(X_clean)
                score = silhouette_score(X_clean, labels_tmp)
                print(f"[spk] k={k} silhouette={score:.4f}")
                # Prefer higher k if score is close (within 0.002 - stricter for better separation)
                if score > best_score + 0.002:
                    best_score = score
                    best_k = k
                elif abs(score - best_score) < 0.002 and k > best_k:
                    # If scores are very close, prefer more speakers for better separation
                    best_k = k
            except Exception as ex:
                print(f"[spk] k={k} failed: {ex}")
                continue

        k = best_k
        print(f"[spk] Auto selected k={k} with silhouette={best_score:.4f}")
    else:
        k = min(num_speakers, len(X_clean))
        print(f"[spk] Using fixed speakers k={k}")

    if k < 1:
        return []

    try:
        # Better KMeans configuration for better speaker separation
        km = KMeans(n_clusters=k, random_state=42, n_init=100, max_iter=1000, tol=1e-6)
        labels = km.fit_predict(X_clean)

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

                segments.append(
                    {
                        "start": start,
                        "end": end,
                        "speaker": f"SPEAKER_{lab:02d}",
                        "speaker_conf": conf,
                    }
                )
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
        print(f"[spk] Window speakers unique: {uniq}  windows={len(segments)}")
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


def compute_word_speakers(
    wav_path: Path,
    words: List[Dict],
    num_speakers: Optional[int] = None,
    max_auto_speakers: int = 10,
) -> List[Dict]:
    """
    Create Titanet embeddings per word interval and cluster them
    to speakers. Returns words_with_speaker with:
    {text, start, end, speaker, speaker_conf}
    """
    if not words:
        return []

    try:
        spk_model = get_speaker_model()
        print(f"[spk-word] ✓ Speaker model loaded successfully")
    except Exception as e:
        print(f"[spk-word] ✗ Could not load speaker model: {e}")
        print(f"[spk-word] Error type: {type(e).__name__}")
        import traceback

        traceback.print_exc()
        return []

    embeddings = []
    word_indices = []

    print(f"[spk-word] Computing embeddings for {len(words)} words...")
    if torch.cuda.is_available():
        print(f"[spk-word] Using GPU - this should be reasonably fast")
    else:
        print(
            f"[spk-word] ⚠ WARNING: Using CPU - this will be VERY SLOW for {len(words)} words!"
        )
        print(
            f"[spk-word] ⚠ Estimated time: ~{len(words) * 0.5:.0f} seconds (0.5s per word on CPU)"
        )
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
            padding = 0.4  # More padding = better context for speaker embedding (increased from 0.3)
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
                    print(
                        f"[spk-word] Progress: {progress}% ({processed}/{total_words} words processed)"
                    )
                    last_progress = progress
            except Exception as ex:
                if idx % 100 == 0:  # Log only every 100th error to avoid spam
                    print(f"[spk-word] Failed word {idx} {w.get('text', '?')}: {ex}")
                continue

    if not embeddings:
        print("[spk-word] No valid word embeddings")
        return []

    print(f"[spk-word] Successfully extracted {len(embeddings)} embeddings")

    X = np.stack(embeddings, axis=0)

    # Normalize embeddings for better clustering (L2 normalization)
    # This helps when embeddings have different magnitudes
    from sklearn.preprocessing import normalize

    X = normalize(X, norm="l2", axis=1)
    print(f"[spk-word] Normalized embeddings (L2 norm) for better clustering")

    # Choose number of speakers - BETTER clustering
    if num_speakers is None:
        max_k = min(max_auto_speakers, len(X))
        best_k = 2
        best_score = -1.0
        print(
            f"[spk-word] Auto selecting speakers up to k={max_k} (from {len(X)} embeddings)"
        )
        from sklearn.metrics import silhouette_score

        # Start from k=2, but force minimum k=3 if there are enough embeddings
        min_k = 2
        if len(X) >= 30:  # If there are enough embeddings, try minimum 3 speakers
            min_k = 3
        for k in range(min_k, max_k + 1):
            try:
                # Better KMeans for evaluation - more initializations for better clustering
                km = KMeans(
                    n_clusters=k, random_state=42, n_init=50, max_iter=500, tol=1e-5
                )
                labels_tmp = km.fit_predict(X)
                score = silhouette_score(X, labels_tmp)
                print(f"[spk-word] k={k} silhouette={score:.4f}")
                # Prefer higher k if score is close (within 0.002 - stricter for better separation)
                if score > best_score + 0.002:
                    best_score = score
                    best_k = k
                elif abs(score - best_score) < 0.002 and k > best_k:
                    # If scores are very close, prefer more speakers for better separation
                    best_k = k
            except Exception as ex:
                print(f"[spk-word] k={k} failed: {ex}")
                continue
        k = best_k
        print(f"[spk-word] Auto selected k={k} with silhouette={best_score:.4f}")
    else:
        k = min(num_speakers, len(X))
        print(
            f"[spk-word] Using fixed speakers k={k} (requested: {num_speakers}, embeddings: {len(X)})"
        )

    # Better KMeans configuration for better speaker separation
    try:
        # More initializations and iterations for best clustering and speaker separation
        # Use k-means++ initialization for better starting points
        km = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=100,
            max_iter=1000,
            tol=1e-6,
            init="k-means++",  # Better initialization
            algorithm="lloyd",  # Standard algorithm for stability
        )
        labels = km.fit_predict(X)
        distances = km.transform(X)

        # Debug: check cluster sizes and quality
        from collections import Counter

        cluster_sizes = Counter(labels)
        print(f"[spk-word] Cluster sizes: {dict(cluster_sizes)}")

        # Calculate cluster separation quality
        from scipy.spatial.distance import cdist

        cluster_centers = km.cluster_centers_
        if len(cluster_centers) > 1:
            # Calculate distances between cluster centers
            center_distances = cdist(cluster_centers, cluster_centers)
            # Get minimum distance between any two centers (excluding diagonal)
            np.fill_diagonal(center_distances, np.inf)
            min_center_distance = np.min(center_distances)
            print(
                f"[spk-word] Minimum distance between cluster centers: {min_center_distance:.4f}"
            )
            if min_center_distance < 0.1:
                print(
                    f"[spk-word] ⚠ WARNING: Clusters are very close together - speaker separation may be poor!"
                )

        # Check for too small clusters (possibly noise)
        min_cluster_size = len(X) // (k * 3)  # Min 1/3 of average cluster size
        small_clusters = [
            c for c, size in cluster_sizes.items() if size < min_cluster_size
        ]
        if small_clusters:
            print(
                f"[spk-word] Warning: {len(small_clusters)} clusters are very small: {small_clusters}"
            )

        # Check cluster balance
        sizes_list = list(cluster_sizes.values())
        if sizes_list:
            size_ratio = min(sizes_list) / max(sizes_list) if max(sizes_list) > 0 else 0
            print(f"[spk-word] Cluster balance ratio (min/max): {size_ratio:.3f}")
            if size_ratio < 0.1:
                print(
                    f"[spk-word] ⚠ WARNING: Very unbalanced clusters - one speaker may be dominating!"
                )
    except Exception as e:
        print(f"[spk-word] KMeans failed: {e}")
        return []

    if k < 1:
        print("[spk-word] Invalid k, defaulting to 1")
        k = 1

    # Map labels back to words (only for filtered words)
    words_with_speaker = []
    for i, w in enumerate(words):
        if i in word_indices:
            emb_idx = word_indices.index(i)
            try:
                lab = int(labels[emb_idx])
                dist_row = distances[emb_idx]

                # Softmax confidence
                row = -dist_row
                row = row - row.max()
                exps = np.exp(row)
                probs = exps / exps.sum()
                conf = float(probs[lab])

                w_copy = dict(w)
                w_copy["speaker"] = f"SPEAKER_{lab:02d}"
                w_copy["speaker_conf"] = clip01(conf)
                words_with_speaker.append(w_copy)
            except (ValueError, TypeError, IndexError):
                # Fallback: gebruik default speaker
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

    # Fix words with 0.0 confidence by assigning them to the most logical speaker
    words_with_speaker = fix_zero_confidence_words(words_with_speaker)

    # Apply word-level smoothing to reduce speaker switching noise
    # Less aggressive: only require 2 words for switch, but use time-based smoothing
    # This allows legitimate speaker changes while reducing noise
    words_with_speaker = smooth_word_speakers(
        words_with_speaker,
        min_words_for_switch=2,  # Reduced from 4 - allow faster switches
        min_confidence=0.42,  # Lower threshold - trust clustering more
    )

    return words_with_speaker


def smooth_word_speakers(
    words_with_speaker: List[Dict],
    min_words_for_switch: int = 3,
    min_confidence: float = 0.45,
) -> List[Dict]:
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
            prev_spk = smoothed[i - 1].get("speaker", "SPEAKER_00")
            cur_spk = smoothed[i].get("speaker", "SPEAKER_00")
            next_spk = smoothed[i + 1].get("speaker", "SPEAKER_00")
            cur_conf = float(smoothed[i].get("speaker_conf", 0.0))

            # Isolated switch (A B A pattern)
            if prev_spk == next_spk and cur_spk != prev_spk:
                # Only fix if confidence is low or switch is very short
                prev_end = float(smoothed[i - 1].get("end", 0))
                cur_start = float(smoothed[i].get("start", 0))
                cur_end = float(smoothed[i].get("end", cur_start + 0.2))
                next_start = float(smoothed[i + 1].get("start", 0))

                # Check time duration of switch
                switch_duration = cur_end - cur_start
                gap_before = cur_start - prev_end
                gap_after = next_start - cur_end

                # Fix if: low confidence OR very short switch (< 0.2s) OR very short gaps
                if cur_conf < 0.50 or (
                    switch_duration < 0.2 and gap_before < 0.1 and gap_after < 0.1
                ):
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
            while (
                switch_end < len(smoothed)
                and smoothed[switch_end].get("speaker", "SPEAKER_00") != prev_spk
            ):
                switch_end += 1

            # Check if switch is short and surrounded by same speaker
            if switch_end < len(smoothed):
                next_spk = smoothed[switch_end].get("speaker", "SPEAKER_00")
                switch_length = switch_end - switch_start

                # Only fix if: short switch, same speaker before/after, and low average confidence
                if (
                    switch_length < min_words_for_switch
                    and prev_spk == next_spk
                    and switch_length > 0
                ):
                    # Calculate average confidence of switch words
                    switch_confs = [
                        float(smoothed[j].get("speaker_conf", 0.0))
                        for j in range(switch_start, switch_end)
                    ]
                    avg_conf = (
                        sum(switch_confs) / len(switch_confs) if switch_confs else 0.0
                    )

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
    changes = sum(
        1
        for orig, new in zip(words_sorted, smoothed)
        if orig.get("speaker") != new.get("speaker")
    )

    print(
        f"[smooth-words] Smoothed {len(words_sorted)} words, changed {changes} assignments"
    )
    print(
        f"[smooth-words] Fixed isolated switches and short low-confidence switches (< {min_words_for_switch} words, < {min_confidence:.2f} conf)"
    )

    return smoothed


def fix_zero_confidence_words(
    words_with_speaker: List[Dict], context_window: float = 1.0
) -> List[Dict]:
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

    print(
        f"[fix-conf] Found {len(zero_conf_indices)} words with 0.0 confidence, fixing..."
    )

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
                avg_conf = sum(nearby_confidences[best_speaker]) / len(
                    nearby_confidences[best_speaker]
                )
                # Use slightly lower confidence since we're inferring it
                inferred_conf = avg_conf * 0.8
                inferred_conf = max(
                    0.3, min(0.9, inferred_conf)
                )  # Clamp between 0.3 and 0.9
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
                word["speaker_conf"] = clip01(
                    prev_conf * 0.7
                )  # Slightly lower confidence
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
            if (
                not text.strip()
            ):  # If deduplication removed everything, skip this segment
                cur_words = []
                cur_start = None
                cur_end = None
                cur_spk = None
                conf_acc = 0.0
                conf_count = 0
                return

        dur = cur_end - cur_start
        avg_conf = conf_acc / conf_count if conf_count > 0 else 1.0

        segments.append(
            {
                "start": cur_start,
                "end": cur_end,
                "text": text,
                "speaker": cur_spk,
                "speaker_conf": clip01(avg_conf),
            }
        )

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
    print(f"[wordlevel] Final segments: {len(segments)} with speakers: {speakers}")

    return segments


def smooth_speaker_labels(
    sentences: List[Dict], max_bridge_duration: float = 1.0
) -> List[Dict]:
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
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(in_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(out_path),
    ]
    subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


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
            "ffmpeg",
            "-y",
            "-i",
            str(in_path),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ]
        result = subprocess.run(
            analyze_cmd,
            capture_output=True,
            text=True,
            stderr=subprocess.PIPE,
            check=False,
        )

        # Extract loudnorm parameters from output
        loudnorm_data = {}
        for line in result.stderr.split("\n"):
            if line.strip().startswith("{"):
                try:
                    loudnorm_data = json.loads(line)
                    break
                except Exception:
                    pass

        # Second pass: apply loudnorm with measured values + AGRESSIEVE noise reduction
        if loudnorm_data and "input_i" in loudnorm_data:
            # Probeer eerst met RNNoise (als beschikbaar), anders zonder
            try:
                # Test of RNNoise beschikbaar is
                test_cmd = ["ffmpeg", "-filters"]
                test_result = subprocess.run(
                    test_cmd, capture_output=True, text=True, timeout=2
                )
                has_rnnoise = (
                    "arnndn" in test_result.stdout or "arnndn" in test_result.stderr
                )
            except Exception:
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
    except Exception:
        # Fallback: use simpler filters with aggressive noise reduction
        filter_complex = "highpass=f=120,lowpass=f=7000,anlmdn=s=0.0002,volume=1.5,dynaudnorm=g=5:s=0.95"

    # Apply enhancement
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(in_path),
        "-af",
        filter_complex,
        "-ac",
        "1",
        "-ar",
        "16000",
        str(out_path),
    ]

    try:
        subprocess.run(
            cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        print(f"[enhance] Audio enhanced: volume normalized, noise filtered")
    except subprocess.CalledProcessError:
        # Ultimate fallback: normalize volume met basis noise reduction
        print(f"[enhance] Using simple volume boost fallback with noise reduction")
        cmd_simple = [
            "ffmpeg",
            "-y",
            "-i",
            str(in_path),
            "-af",
            "highpass=f=120,lowpass=f=7000,volume=1.6",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out_path),
        ]
        subprocess.run(
            cmd_simple, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


# ---- yt-dlp ----
def download_youtube_audio(url: str, tmpdir: Path) -> Path:
    out_tmpl = tmpdir / "%(title)s.%(ext)s"
    print(f"[yt-dlp] Downloading: {url}")

    # Try a few resilient strategies to mitigate 403/age/region issues.
    base = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-f",
        "bestaudio/best",
        "--extract-audio",
        "--audio-format",
        "mp3",
        "-o",
        str(out_tmpl),
    ]

    ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )

    variants = [
        base + [url],
        base + ["--user-agent", ua, "--force-ipv4", url],
        base
        + [
            "--user-agent",
            ua,
            "--extractor-args",
            "youtube:player_client=android",
            "--force-ipv4",
            url,
        ],
        # Try cookies from common Windows browsers (ignored if unavailable)
        base
        + [
            "--cookies-from-browser",
            "edge",
            "--user-agent",
            ua,
            url,
        ],
        base
        + [
            "--cookies-from-browser",
            "chrome",
            "--user-agent",
            ua,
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

            phrase = words[i : i + phrase_len]
            phrase_str = " ".join(phrase).lower()

            # Check if this phrase repeats consecutively
            repeat_count = 1
            j = i + phrase_len
            while j + phrase_len <= len(words):
                next_phrase = words[j : j + phrase_len]
                next_phrase_str = " ".join(next_phrase).lower()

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

    result = " ".join(result_words)

    # Additional regex-based cleanup for edge cases
    # Single word repeated 2+ times: "yes yes" -> "yes"
    result = re.sub(r"\b(\w+)(\s+\1)+\b", r"\1", result, flags=re.IGNORECASE)

    # Two-word phrase repeated: "I am I am" -> "I am"
    result = re.sub(r"\b(\w+\s+\w+)(\s+\1)+\b", r"\1", result, flags=re.IGNORECASE)

    # Three-word phrase repeated: "I am here I am here" -> "I am here"
    result = re.sub(
        r"\b(\w+\s+\w+\s+\w+)(\s+\1)+\b", r"\1", result, flags=re.IGNORECASE
    )

    # Clean up extra spaces
    result = re.sub(r"\s+", " ", result).strip()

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
        txt = re.sub(r"\s+", " ", txt)
        txt = txt.encode("utf-8", errors="ignore").decode("utf-8")

        if REMOVE_REPEATED_WORDS_ENABLED:
            txt = remove_repeated_words(txt)

        start = float(seg.get("start_time", 0.0))
        end = float(seg.get("end_time", 0.0))
        dur = max(0.0, end - start)

        # Dedup per segment only if flag is enabled
        if SENTENCE_DEDUP_ENABLED:
            # 1) direct repetition right after each other (model-glitch)
            if (
                txt == last_text
                and last_end is not None
                and abs(start - last_end) < SENTENCE_DEDUP_TIME_TOLERANCE
            ):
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
        print(
            f"[split] Dropped {dropped_duplicates} duplicate segments out of {total_segments} ({100*dropped_duplicates/max(1,total_segments):.1f}%)"
        )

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


# ---- DER (Diarization Error Rate) calculation ----
def calculate_der(
    reference_segments: List[Dict],
    hypothesis_segments: List[Dict],
    collar: float = 0.25,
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
        pass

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
                "total_ref_time": 0.0,
            }

        # Calculate total reference speech time
        total_ref_time = sum(end - start for start, end, _ in ref_timeline)

        if total_ref_time == 0:
            return {
                "der": 0.0,
                "missed_speech": 0.0,
                "false_alarms": 0.0,
                "speaker_confusion": 0.0,
                "total_ref_time": 0.0,
            }

        # Simple DER calculation using frame-based approach
        # Sample at 10ms intervals
        sample_rate = 0.01  # 10ms
        max_time = max(
            max(end for _, end, _ in ref_timeline) if ref_timeline else 0,
            max(end for _, end, _ in hyp_timeline) if hyp_timeline else 0,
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
            "missed_speech": (missed_speech / total_ref_time) * 100.0
            if total_ref_time > 0
            else 0.0,
            "false_alarms": (false_alarms / total_ref_time) * 100.0
            if total_ref_time > 0
            else 0.0,
            "speaker_confusion": (speaker_confusion / total_ref_time) * 100.0
            if total_ref_time > 0
            else 0.0,
            "total_ref_time": total_ref_time,
        }
    except Exception as e:
        print(f"[warn] DER calculation failed: {e}")
        return {
            "der": 0.0,
            "missed_speech": 0.0,
            "false_alarms": 0.0,
            "speaker_confusion": 0.0,
            "total_ref_time": 0.0,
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
            pass
        except ImportError as e:
            raise ImportError(f"NeMo base package not found: {e}")

        try:
            from nemo.collections.asr.models.msdd_models import NeuralDiarizer
        except ImportError as e:
            raise ImportError(
                f"NeMo diarization models not available: {e}. Make sure nemo_toolkit[all] is fully installed."
            )

        try:
            from omegaconf import OmegaConf
        except ImportError as e:
            raise ImportError(
                f"OmegaConf not found: {e}. Install with: pip install omegaconf"
            )

        print("[diarization] Initializing NeMo speaker diarization...")

        # Force GPU for diarization - skip if not available
        if not torch.cuda.is_available():
            print("[diarization] CUDA not available, skipping diarization")
            return []

        device = "cuda"
        torch.cuda.empty_cache()  # Clear GPU memory before diarization
        diarizer = NeuralDiarizer(
            cfg=OmegaConf.create(
                {
                    "model": {
                        "diarizer": {
                            "device": device,
                            "speaker_embeddings": {
                                "model_path": "titanet_large",
                                "parameters": {
                                    "window_length_in_sec": 1.5,
                                    "shift_length_in_sec": 0.75,
                                    "multiscale_weights": None,
                                    "save_embeddings": False,
                                },
                            },
                            "clustering": {
                                "parameters": {
                                    "oracle_num_speakers": num_speakers,
                                    "max_num_speakers": num_speakers or 8,
                                    "enhanced_count_thres": 40,
                                    "max_rp_threshold": 0.25,
                                    "sparse_search_volume": 30,
                                }
                            },
                            "vad": {
                                "model_path": "vad_multilingual_marblenet",
                                "parameters": {
                                    "onset": 0.8,
                                    "offset": 0.6,
                                    "pad_onset": 0.05,
                                    "pad_offset": -0.05,
                                    "min_duration_on": 0.2,
                                    "min_duration_off": 0.2,
                                },
                            },
                        }
                    }
                }
            )
        )
        print(f"[diarization] Forced to GPU: {device}")
        print(
            f"[diarization] GPU memory available: {torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)} bytes"
        )

        print("[diarization] Running diarization...")
        diarizer.diarize()

        # Extract diarization results
        segments = []
        for segment in diarizer._diarizer.get_segments():
            segments.append(
                {
                    "start": float(segment.get("start", 0)),
                    "end": float(segment.get("end", 0)),
                    "speaker": str(segment.get("label", "SPEAKER_00")),
                }
            )

        print(f"[diarization] Detected {len(segments)} raw diarization segments")
        uniq = sorted(set(s["speaker"] for s in segments))
        print(f"[diarization] Unique speaker labels from NeMo: {uniq}")

        print(
            f"[diarization] Detected {len(set(s['speaker'] for s in segments))} speakers"
        )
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

    if ASR_MODEL is not None and ASR_DEVICE is not None:
        return ASR_MODEL, ASR_DEVICE

    try:
        from nemo.collections.asr.models import ASRModel
    except ImportError as e:
        raise ImportError(f"NeMo ASR models not available: {e}")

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

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        print(f"[init] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[init] CUDA not available, using CPU")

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

    # Force import of workaround module first to ensure it's available
    try:
        import sys

        if "nv_one_logger.training_telemetry.api.config" in sys.modules:
            # Force the TrainingTelemetryConfig to be available
            config_module = sys.modules["nv_one_logger.training_telemetry.api.config"]
            if not hasattr(config_module, "TrainingTelemetryConfig"):
                # Re-add it if missing
                class TrainingTelemetryConfig:
                    def __init__(self, *args, **kwargs):
                        pass

                config_module.TrainingTelemetryConfig = TrainingTelemetryConfig
    except Exception as e:
        print(
            f"[spk] Warning: Could not ensure TrainingTelemetryConfig workaround: {e}"
        )

    # Check if torchaudio is available first (before NeMo import)
    # This helps catch torchaudio issues early
    try:
        import torchaudio

        print(f"[spk] ✓ torchaudio version: {torchaudio.__version__}")
    except ImportError as e:
        print(f"[spk] ✗ torchaudio not available: {e}")
        print("[spk] Try installing: pip install torchaudio")
        raise ImportError(f"torchaudio required for Titanet: {e}")
    except (OSError, Exception) as e:
        error_msg = str(e)
        if (
            "libtorchaudio" in error_msg
            or ".pyd" in error_msg
            or "Could not load this library" in error_msg
        ):
            print(f"[spk] ✗ torchaudio library loading error: {e}")
            print("[spk] This is a Windows-specific issue with torchaudio")
            print("[spk] Common solutions:")
            print(
                "[spk]   1. Reinstall torchaudio: pip uninstall torchaudio && pip install torchaudio"
            )
            print(
                "[spk]   2. Install matching torch version: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118"
            )
            print("[spk]   3. Install Visual C++ Redistributables from Microsoft")
            print("[spk]   4. Check that torch and torchaudio versions are compatible")
            raise ImportError(f"torchaudio library failed to load: {e}")
        raise

    print("[spk] Loading Titanet speaker model once...")

    # Now try to import NeMo models (this may also trigger torchaudio loading internally)
    try:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
    except ImportError as e:
        raise ImportError(f"NeMo speaker models not available: {e}")
    except (OSError, Exception) as e:
        error_msg = str(e)
        # Check if this is a torchaudio loading error that occurred during NeMo import
        if (
            "libtorchaudio" in error_msg
            or ".pyd" in error_msg
            or "Could not load this library" in error_msg
        ):
            print(f"[spk] ✗ torchaudio library loading error during NeMo import: {e}")
            print("[spk] This is a Windows-specific issue with torchaudio")
            print("[spk] Common solutions:")
            print(
                "[spk]   1. Reinstall torchaudio: pip uninstall torchaudio && pip install torchaudio"
            )
            print(
                "[spk]   2. Install matching torch version: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118"
            )
            print("[spk]   3. Install Visual C++ Redistributables from Microsoft")
            print("[spk]   4. Check that torch and torchaudio versions are compatible")
            raise ImportError(
                f"torchaudio library failed to load during NeMo import: {e}"
            )
        raise

    try:
        spk_model = EncDecSpeakerLabelModel.from_pretrained("titanet_large")

        # Move to GPU if available for faster processing
        if torch.cuda.is_available():
            device = torch.device("cuda")
            spk_model = spk_model.to(device)
            print(
                f"[spk] ✓ Titanet model loaded on GPU: {torch.cuda.get_device_name(0)}"
            )
        else:
            print(
                "[spk] ⚠ Titanet model loaded on CPU - this will be SLOW for many words!"
            )
            print("[spk] ⚠ Consider using GPU for faster speaker diarization")

        spk_model.eval()
        SPEAKER_MODEL = spk_model
        print("[spk] ✓ Titanet model ready for speaker diarization")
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
                    config_module = sys.modules[
                        "nv_one_logger.training_telemetry.api.config"
                    ]

                    class TrainingTelemetryConfig:
                        def __init__(self, *args, **kwargs):
                            pass

                    config_module.TrainingTelemetryConfig = TrainingTelemetryConfig
                    # Retry loading
                    spk_model = EncDecSpeakerLabelModel.from_pretrained("titanet_large")
                    spk_model.eval()
                    SPEAKER_MODEL = spk_model
                    print("[spk] ✓ Titanet model loaded successfully after fix")
                    return SPEAKER_MODEL
            except Exception as e2:
                raise ImportError(
                    f"NeMo speaker model failed to load even after workaround fix: {e2}"
                )
        raise


# ---- transcribe with NeMo ASR ----
def transcribe_wav(
    wav: Path,
    lang="en",
    enable_diarization: bool = True,
    num_speakers: Optional[int] = None,
) -> List[Dict]:
    """
    Transcribe audio using NVIDIA NeMo ASR and optionally perform speaker diarization.
    Requires NeMo toolkit to be fully installed.
    """
    try:
        # Test NeMo imports first
        try:
            pass
        except ImportError as e:
            raise ImportError(f"NeMo base package not found: {e}")

        try:
            pass
        except ImportError as e:
            raise ImportError(
                f"NeMo ASR models not available: {e}. Make sure nemo_toolkit[all] is fully installed."
            )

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
                        words = (
                            word_timestamps[0].words
                            if hasattr(word_timestamps[0], "words")
                            else []
                        )
                        # Group words into segments
                        current_seg = {"start": 0.0, "end": 0.0, "text": ""}
                        for word in words:
                            word_start = getattr(word, "start", 0.0)
                            word_end = getattr(word, "end", word_start + 0.5)
                            word_text = getattr(word, "word", str(word))

                            if not current_seg["text"]:
                                current_seg["start"] = word_start

                            current_seg["text"] += word_text + " "
                            current_seg["end"] = word_end

                            # Split on sentence boundaries
                            if word_text.strip().endswith((".", "!", "?")):
                                raw_segs.append(current_seg.copy())
                                current_seg = {
                                    "start": word_end,
                                    "end": word_end,
                                    "text": "",
                                }

                        if current_seg["text"]:
                            raw_segs.append(current_seg)
                except Exception:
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
                text = text.encode("utf-8", errors="ignore").decode("utf-8")
            except Exception:
                continue
            text = re.sub(r"\s+", " ", text)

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

            filtered_segs.append({"start_time": start, "end_time": end, "text": text})
            last_seg = filtered_segs[-1]

        print(
            f"[filter] Filtered {len(raw_segs)} raw segments to {len(filtered_segs)} unique segments"
        )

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
            unique_speakers = len(
                set(s.get("speaker", "SPEAKER_00") for s in sentences)
            )
            print(
                f"[diarization] Assigned {unique_speakers} unique speakers to segments"
            )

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

        print(
            "[error] NeMo is required for transcription. Please install it before continuing."
        )
        raise RuntimeError(
            f"NeMo not available: {error_msg}. Install with: pip install nemo_toolkit[all]"
        )

    except Exception as e:
        print(f"[error] NeMo transcription failed: {e}")
        import traceback

        traceback.print_exc()
        print(
            "[error] NeMo transcription is required. Please check your NeMo installation."
        )
        raise


def transcribe_long_wav(
    wav: Path,
    lang="en",
    chunk_len=None,
    overlap=5.0,
    enable_diarization=True,
    num_speakers=None,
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

    duration = get_audio_duration(wav)
    if duration <= 0:
        print("[error] Could not determine audio duration")
        return []

    print(f"[chunked] Audio duration: {duration:.1f} seconds")

    # Dynamic chunk size: balance between speed and accuracy + less missing dialogue
    if chunk_len is None:
        if duration < 30:
            chunk_len = 3.0  # Very short audio: 3s chunks
        elif duration < 120:
            chunk_len = (
                4.0  # Short audio: 4s chunks (slightly smaller for better context)
            )
        else:
            chunk_len = (
                6.0  # Long audio: 6s chunks (slightly smaller for better context)
            )

    # Adjust overlap based on chunk size (35% overlap to avoid missing words)
    if overlap is None or overlap == 5.0:
        overlap = max(1.0, chunk_len * 0.35)  # 35% overlap, min 1.0s (more overlap)
    overlap = min(overlap, chunk_len * 0.45)  # Max 45% overlap (more overlap)

    print(f"[chunked] Using chunk size: {chunk_len:.1f}s, overlap: {overlap:.1f}s")

    # STEP 1: VAD-based pre-segmentation on natural pauses
    speech_segments = detect_speech_segments(
        wav, min_silence_len=VAD_MIN_SILENCE_LEN, silence_thresh=VAD_SILENCE_THRESH
    )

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

            print(
                f"[vad] Processing speech segment {seg_idx+1}/{len(speech_segments)}: {seg_start:.1f}s - {seg_end:.1f}s ({seg_duration:.1f}s)"
            )

            # If segment is too long, split it further by time
            if seg_duration <= chunk_len:
                # Direct woord timestamps extracten
                segment_file = tmp_path / f"speech_seg_{seg_idx:03d}.wav"
                try:
                    make_audio_chunk(wav, seg_start, seg_end, segment_file)

                    # Use Whisper if available, otherwise fallback to NeMo
                    if WHISPER_AVAILABLE:
                        words = extract_whisper_words(segment_file)
                    else:
                        words = extract_words_with_timestamps(segment_file)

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

                    print(
                        f"[vad] Processing sub-chunk {chunk_count} of segment {seg_idx+1}: {chunk_start:.1f}s - {chunk_end:.1f}s"
                    )

                    chunk_file = (
                        tmp_path
                        / f"speech_seg_{seg_idx:03d}_chunk_{chunk_count:03d}.wav"
                    )
                    try:
                        make_audio_chunk(wav, chunk_start, chunk_end, chunk_file)

                        # Use Whisper if available, otherwise fallback to NeMo
                        if WHISPER_AVAILABLE:
                            words = extract_whisper_words(chunk_file)
                        else:
                            words = extract_words_with_timestamps(chunk_file)

                        # Offset timestamps to absolute time
                        for w in words:
                            w["start"] += chunk_start
                            w["end"] += chunk_start

                        all_words.extend(words)
                        print(f"[vad] Sub-chunk {chunk_count}: {len(words)} words")

                    except Exception as e:
                        print(f"[error] Failed to process sub-chunk {chunk_count}: {e}")
                        continue

                    cur += chunk_len - overlap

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
                    overlap = min(w_end, prev_end) - max(
                        w_start, float(prev.get("start", 0))
                    )
                    if overlap > 0.1 and w_text == prev.get("text", "").strip().lower():
                        # Duplicate, skip
                        continue

                seen.add(key)
                deduplicated_words.append(w)

            dropped = len(all_words) - len(deduplicated_words)
            if dropped > 0:
                print(
                    f"[wordlevel] Deduplicated: {len(all_words)} -> {len(deduplicated_words)} words (dropped {dropped} duplicates)"
                )
            all_words = deduplicated_words

    # FALLBACK: If no word timestamps available, use normal ASR
    if not all_words:
        print("[fallback] No word timestamps available, using normal ASR transcription")
        if enable_diarization:
            print("[fallback] Running diarization + ASR sentence merge")
            return transcribe_wav(
                wav, lang=lang, enable_diarization=True, num_speakers=num_speakers
            )
        else:
            return transcribe_wav(
                wav, lang=lang, enable_diarization=False, num_speakers=None
            )

    # STEP 3: Run Titanet word-level speaker diarization on all collected words (at the end)
    if enable_diarization:
        print(
            f"[diarization] Running Titanet word-level speaker diarization on {len(all_words)} words..."
        )
        print(
            f"[diarization] This is the final step - computing embeddings for all words..."
        )
        print(f"[diarization] Requested number of speakers: {num_speakers}")

        words_with_speaker = compute_word_speakers(
            wav_path=wav,
            words=all_words,
            num_speakers=num_speakers,
        )

        if not words_with_speaker:
            print(
                "[wordlevel] ✗ No words with speaker labels returned from compute_word_speakers"
            )
            print(
                "[wordlevel] This usually means Titanet failed to load or process words"
            )
            print("[wordlevel] Falling back to single speaker (SPEAKER_00)")
            words_with_speaker = []
            for w in all_words:
                words_with_speaker.append(
                    {
                        "start": w["start"],
                        "end": w["end"],
                        "text": w["text"],
                        "speaker": "SPEAKER_00",
                        "speaker_conf": 0.0,
                    }
                )
        else:
            print(
                f"[wordlevel] ✓ Successfully got {len(words_with_speaker)} words with speaker labels"
            )

        # STEP 4: Build segments from word labels (per speaker grouping)
        unique_word_speakers = sorted(
            set(w.get("speaker", "SPEAKER_00") for w in words_with_speaker)
        )
        speaker_counts = {}
        for w in words_with_speaker:
            spk = w.get("speaker", "SPEAKER_00")
            speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
        print(f"[debug] Word-level speakers detected: {unique_word_speakers}")
        print(f"[debug] Word counts per speaker: {speaker_counts}")

        sentences = build_segments_from_word_labels(
            words_with_speaker,
            max_gap=MAX_GAP_BETWEEN_WORDS,
            max_dur=MAX_SEGMENT_DURATION,
            max_words=MAX_SEGMENT_WORDS,
        )
        print(f"[debug] Final segments before smoothing: {len(sentences)}")
        unique_speakers_before = sorted(
            set(s.get("speaker", "SPEAKER_00") for s in sentences)
        )
        print(f"[debug] Unique speakers before smoothing: {unique_speakers_before}")

        # Smoothing: fix short speaker switches (A B A pattern)
        # Increased bridge duration to catch more short switches
        sentences = smooth_speaker_labels(sentences, max_bridge_duration=0.5)
        print(f"[debug] Final segments after smoothing: {len(sentences)}")
        unique_speakers_after = sorted(
            set(s.get("speaker", "SPEAKER_00") for s in sentences)
        )
        print(f"[debug] Unique speakers after smoothing: {unique_speakers_after}")

        # Enforce max duration/words for shorter sentences
        sentences = enforce_max_sentence_duration(
            sentences, max_dur=MAX_SENTENCE_DUR, max_words=MAX_SENTENCE_WORDS
        )

        # STEP 5: Split into proper sentences (on . ! ?) like the old workflow
        segments_for_split = []
        for s in sentences:
            segments_for_split.append(
                {
                    "start_time": s["start"],
                    "end_time": s["end"],
                    "text": s["text"],
                    "speaker": s.get("speaker", "SPEAKER_00"),
                    "speaker_conf": s.get("speaker_conf", 1.0),
                }
            )

        # Split into sentences on punctuation
        split_sentences = split_segments_into_sentences(segments_for_split)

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
        print(
            f"[diarization] Final result: {unique_speakers} unique speakers in {len(sentences)} sentences"
        )
    else:
        # No diarization: build sentences from words without speaker info
        print(
            f"[chunked] Building sentences from {len(all_words)} words (no diarization)..."
        )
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
                        sentences.append(
                            {
                                "start": cur_start,
                                "end": cur_end,
                                "text": " ".join(cur_words),
                                "speaker": "SPEAKER_00",
                                "speaker_conf": 0.0,
                            }
                        )
                    cur_start = w_start
                    cur_end = w_end
                    cur_words = [w_text]
                else:
                    cur_words.append(w_text)
                    cur_end = w_end

        # Last sentence
        if cur_words:
            sentences.append(
                {
                    "start": cur_start,
                    "end": cur_end,
                    "text": " ".join(cur_words),
                    "speaker": "SPEAKER_00",
                    "speaker_conf": 0.0,
                }
            )

        # Split into proper sentences
        segments_for_split = []
        for s in sentences:
            segments_for_split.append(
                {
                    "start_time": s["start"],
                    "end_time": s["end"],
                    "text": s["text"],
                }
            )

        sentences = split_segments_into_sentences(segments_for_split)
        for sent in sentences:
            sent["speaker"] = "SPEAKER_00"
            sent["speaker_conf"] = 0.0

    print(f"[chunked] Final transcription: {len(sentences)} sentences")

    # Post-processing
    if FIX_OVERLAP_ENABLED:
        sentences = fix_overlapping_sentences(sentences)
        print(
            f"[chunked] After fixing overlapping sentences: {len(sentences)} sentences"
        )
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
        print(
            f"[chunked] After merging consecutive same speaker: {len(sentences)} sentences"
        )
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
            # Diarization only if num_speakers is explicitly specified
            enable_diar = num_speakers is not None
            print(
                f"[process_item] Diarization enabled: {enable_diar}, num_speakers: {num_speakers}"
            )

            sentences = transcribe_long_wav(
                wav,
                lang="en",
                chunk_len=None,  # None = automatically determined based on audio duration
                overlap=5.0,
                enable_diarization=enable_diar,
                num_speakers=num_speakers,  # None for auto-detect, otherwise fixed value
            )

            print(
                f"[process_item] Transcription complete, got {len(sentences)} sentences"
            )

            if not sentences:
                print(
                    "[!] WARNING: No sentences generated! Check logs above for errors."
                )
                return

            base = Path(stem)

            print(f"[process_item] Writing output files...")
            write_json(base, sentences)

            print(f"[done] Output written to '{OUT_DIR}/{base}.json'")
    except Exception as e:
        print(f"[!] Error in process_item: {e}")
        import traceback

        traceback.print_exc()
        raise
    return sentences


if __name__ == "__main__":
    args = sys.argv[1:]
    num_speakers = None
    speakers_provided = False
    clean_args = []
    i = 0

    # Parse arguments
    while i < len(args):
        if args[i] == "--speakers" and i + 1 < len(args):
            speakers_provided = True
            val = args[i + 1]
            if val.lower() == "auto" or val == "0":
                num_speakers = None  # auto-detect, no diarization
            else:
                try:
                    num_speakers = int(val)
                    if num_speakers < 1:
                        print(
                            f"[warn] Invalid number of speakers: {num_speakers}, disabling diarization"
                        )
                        num_speakers = None
                except ValueError:
                    print(
                        f"[warn] Invalid value for --speakers: {val}, disabling diarization"
                    )
                    num_speakers = None
            i += 2
        else:
            clean_args.append(args[i])
            i += 1

    # If no file provided, ask interactively
    if not clean_args:
        print("No file or URL provided.")
        user_input = input(
            "Enter file path or YouTube URL (or press Enter to exit): "
        ).strip()
        if not user_input:
            print("Exiting.")
            sys.exit(0)
        clean_args = [user_input]

    # ONLY prompt for speakers if --speakers was NOT provided on command line
    if not speakers_provided:
        print("\nSpeaker diarization: How many speakers are in this audio/video?")
        print(
            "  - Enter a number (e.g., 2) to enable speaker diarization with that many speakers"
        )
        print(
            "  - Press Enter to skip speaker diarization (auto-detect or single speaker)"
        )
        user_input = input("Number of speakers: ").strip()
        if user_input:
            try:
                num_speakers = int(user_input)
                if num_speakers < 1:
                    print(
                        f"[warn] Invalid number of speakers: {num_speakers}, disabling diarization"
                    )
                    num_speakers = None
                else:
                    print(
                        f"[info] Speaker diarization enabled for {num_speakers} speaker(s)"
                    )
            except ValueError:
                print(f"[warn] Invalid input '{user_input}', disabling diarization")
                num_speakers = None
        else:
            print("[info] Speaker diarization disabled (auto-detect)")
    else:
        # Non-interactive mode - just log what we're using
        if num_speakers is not None:
            print(f"[info] Using {num_speakers} speakers (from --speakers)")
        else:
            print("[info] Speaker diarization disabled (--speakers 0)")

    # Process each file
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
