#!/usr/bin/env python3
"""
Whisper word-level timestamp extraction.
Uses faster-whisper for reliable word timestamps.
"""
import warnings

# Suppress deprecation warnings from ctranslate2
warnings.filterwarnings("ignore", category=UserWarning, module="ctranslate2")
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)

from pathlib import Path
from typing import Dict, List

WHISPER_MODEL = None


def get_whisper_model():
    """Load Whisper model once and reuse it."""
    global WHISPER_MODEL
    if WHISPER_MODEL is not None:
        return WHISPER_MODEL

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError(
            "faster-whisper not installed. Install with: pip install faster-whisper"
        )

    import torch

    # Use GPU if available
    if torch.cuda.is_available():
        device = "cuda"
        compute_type = "float16"
        print(
            f"[whisper] Loading Whisper large-v3 model on GPU ({torch.cuda.get_device_name(0)}) with float16..."
        )
    else:
        device = "cpu"
        compute_type = "int8"
        print(f"[whisper] Loading Whisper large-v3 model on CPU with int8...")

    model_name = "large-v3"
    WHISPER_MODEL = WhisperModel(model_name, device=device, compute_type=compute_type)
    print(f"[whisper] Model ready: {model_name} with {compute_type} precision")
    return WHISPER_MODEL


def extract_whisper_words(audio_path: Path) -> List[Dict]:
    """
    Extract word-level timestamps using Whisper.
    Returns list of: {"text": str, "start": float, "end": float}
    """
    try:
        model = get_whisper_model()
    except Exception as e:
        print(f"[whisper] Could not load model: {e}")
        return []

    try:
        # BALANCE: speed + accuracy + preserve content
        # Good beam_size for accuracy without being too slow
        try:
            segments, info = model.transcribe(
                str(audio_path),
                word_timestamps=True,
                beam_size=5,  # Reasonable for speed and accuracy
                best_of=5,  # Reasonable number of runs
                temperature=0.0,  # Deterministic - consistent results
                patience=1.0,  # Reasonable patience for speed
                length_penalty=1.0,  # Neutral length penalty
                suppress_blank=True,  # Suppress blank tokens
                suppress_tokens=[-1],  # Suppress special tokens
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=150,  # Good balance
                    threshold=0.35,  # Good balance
                ),
                condition_on_previous_text=True,
                # initial_prompt="This is a natural conversation between multiple speakers in English.",
                language="en",  # Force English for better accuracy
                compression_ratio_threshold=2.4,  # Less aggressive - preserve more content
                log_prob_threshold=-1.2,  # Lower threshold - preserve more words
                no_speech_threshold=0.6,  # Reasonable threshold
                repetition_penalty=1.1,  # Less aggressive
                no_repeat_ngram_size=2,  # Less aggressive
            )

            # Log quality metrics
            lang_prob = getattr(info, "language_probability", 0.0)
            avg_logprob = getattr(info, "avg_logprob", -1.0)
            comp_ratio = getattr(info, "compression_ratio", 1.0)
            print(
                f"[whisper] Quality: lang_prob={lang_prob:.3f}, avg_logprob={avg_logprob:.3f}, comp_ratio={comp_ratio:.2f}"
            )

        except Exception as e:
            print(f"[whisper] Primary config failed ({e}), using fallback...")
            # Fallback with basic parameters
            segments, info = model.transcribe(
                str(audio_path),
                word_timestamps=True,
                beam_size=5,
                best_of=5,
                temperature=0.0,
                patience=1.0,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=150, threshold=0.35),
                condition_on_previous_text=True,
                initial_prompt="This is a conversation between multiple speakers in English.",
                language="en",
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.2,
                no_speech_threshold=0.6,
                repetition_penalty=1.1,
            )

        words: List[Dict] = []
        import re

        # Less aggressive filtering - preserve more content
        for seg in segments:
            if not seg.words:
                continue

            for w in seg.words:
                if w.start is None or w.end is None:
                    continue

                # Clean word text - remove rare characters
                word_text = w.word.strip()
                if not word_text:
                    continue

                # Filter rare characters (emoji, non-ASCII, etc.)
                # Preserve only normal letters, numbers, and basic punctuation
                word_text = re.sub(
                    r'[^\w\s.,!?;:\'"()\-À-ÿ]', "", word_text, flags=re.UNICODE
                )
                word_text = word_text.strip()

                # Skip if there are no normal letters
                if not word_text or not re.search(r"[a-zA-ZÀ-ÿ]", word_text):
                    continue

                words.append(
                    {
                        "text": word_text,
                        "start": float(w.start),
                        "end": float(w.end),
                    }
                )

        words.sort(key=lambda x: x["start"])
        print(f"[whisper] Extracted {len(words)} words from {audio_path.name}")
        return words

    except Exception as e:
        print(f"[whisper] Error transcribing {audio_path.name}: {e}")
        return []
