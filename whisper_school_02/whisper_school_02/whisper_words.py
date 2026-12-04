#!/usr/bin/env python3
"""
Whisper word-level timestamp extraction.
Uses faster-whisper for reliable word timestamps.

Copyright (c) 2026 Jeremy van Gorp
Licensed under the MIT License. See LICENSE for details.
"""
import warnings
# Suppress deprecation warnings from ctranslate2
warnings.filterwarnings("ignore", category=UserWarning, module="ctranslate2")
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)

from pathlib import Path
from typing import List, Dict, Optional, Tuple

WHISPER_MODEL = None


def get_whisper_model():
    """Load Whisper model once and reuse it."""
    global WHISPER_MODEL
    if WHISPER_MODEL is not None:
        return WHISPER_MODEL
    
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError("faster-whisper not installed. Install with: pip install faster-whisper")
    
    import torch
    # Always use CPU with int8 quantization (as we always did)
    # faster-whisper uses int8 for CPU quantization (float8 not directly supported)
    device = "cpu"
    compute_type = "int8"  # CPU-friendly quantized mode
    print(f"[whisper] Loading Whisper large-v3 model on {device} with {compute_type}...")
    
    # large-v3 is the best available model for accuracy
    # Alternatives: large-v2 (slightly older), medium (faster but less accurate)
    model_name = "large-v3"  # Best for accuracy and hallucination reduction
    
    try:
        WHISPER_MODEL = WhisperModel(model_name, device=device, compute_type=compute_type)
        print(f"[whisper] Model ready: {model_name} with {compute_type} precision on CPU")
    except Exception as e:
        print(f"[whisper] ✗ Failed to load model: {e}")
        raise
    
    return WHISPER_MODEL


def detect_language_weighted(audio_path: Path, target_languages: List[str] = ["nl", "en"]) -> Tuple[str, float]:
    """
    Detect the dominant language in audio segment by checking language probabilities.
    
    Args:
        audio_path: Path to audio file
        target_languages: List of language codes to check (e.g., ["nl", "en"])
    
    Returns:
        Tuple of (detected_language, confidence) - the language with highest probability
    """
    try:
        model = get_whisper_model()
    except Exception as e:
        print(f"[whisper] Could not load model for language detection: {e}")
        return (target_languages[0] if target_languages else "en", 0.5)
    
    try:
        # Quick language detection - just detect, don't transcribe
        # Use minimal settings for fast detection
        segments, info = model.transcribe(
            str(audio_path),
            language=None,  # Auto-detect
            task="transcribe",
            beam_size=1,  # Fast detection
            best_of=1,
            temperature=0.0,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=150, threshold=0.35),
            word_timestamps=False,  # Don't need word timestamps for detection
        )
        
        # Consume segments to avoid warnings (we only need the info object)
        _ = list(segments)
        
        # Get detected language and probability
        detected_lang = getattr(info, 'language', 'unknown')
        lang_prob = getattr(info, 'language_probability', 0.0)
        
        # If detected language is in our target languages, use it
        if detected_lang in target_languages:
            return (detected_lang, lang_prob)
        
        # If not in target languages, check if we should use the first target language
        # or if probability is high enough, trust the detection
        if lang_prob > 0.7:
            # High confidence in detected language, even if not in target list
            return (detected_lang, lang_prob)
        
        # Low confidence or not in target list - default to first target language
        return (target_languages[0], 0.5)
        
    except Exception as e:
        print(f"[whisper] Language detection failed: {e}, defaulting to {target_languages[0]}")
        return (target_languages[0] if target_languages else "en", 0.5)


def translate_words_to_language(words: List[Dict], target_lang: str, source_audio_path: Optional[Path] = None) -> List[Dict]:
    """
    Translate words to target language using Whisper.
    
    Args:
        words: List of word dicts with "text", "start", "end"
        target_lang: Target language code ("en" or "nl")
        source_audio_path: Optional audio path for context (if available)
    
    Returns:
        List of translated words with same timestamps
    """
    try:
        model = get_whisper_model()
    except Exception as e:
        print(f"[whisper] Could not load model for translation: {e}")
        return words  # Return original if translation fails
    
    # Group words into sentences for better translation
    sentences = []
    current_sentence = {"words": [], "start": None, "end": None}
    
    for word in words:
        if current_sentence["start"] is None:
            current_sentence["start"] = word["start"]
        current_sentence["words"].append(word)
        current_sentence["end"] = word["end"]
        
        # End sentence on punctuation
        text = word.get("text", "")
        if text and text[-1] in ".!?":
            sentences.append(current_sentence)
            current_sentence = {"words": [], "start": None, "end": None}
    
    if current_sentence["words"]:
        sentences.append(current_sentence)
    
    translated_words = []
    for sent in sentences:
        # Combine words into sentence text
        sent_text = " ".join(w.get("text", "") for w in sent["words"])
        if not sent_text.strip():
            translated_words.extend(sent["words"])
            continue
        
        try:
            # Translate the sentence
            segments, info = model.transcribe(
                sent_text,  # Whisper can handle text input
                task="translate",
                language=None,  # Auto-detect source
                beam_size=3,
                best_of=3,
                temperature=0.0,
            )
            
            # Get translated text
            translated_text = ""
            for seg in segments:
                translated_text += seg.text + " "
            translated_text = translated_text.strip()
            
            # Split translated text back into words (simple approach)
            translated_parts = translated_text.split()
            original_count = len(sent["words"])
            
            # Distribute translated words proportionally
            if translated_parts and original_count > 0:
                for i, orig_word in enumerate(sent["words"]):
                    if i < len(translated_parts):
                        translated_words.append({
                            "text": translated_parts[i],
                            "start": orig_word["start"],
                            "end": orig_word["end"],
                        })
                    else:
                        # Keep original if translation has fewer words
                        translated_words.append(orig_word)
            else:
                # Fallback: keep original
                translated_words.extend(sent["words"])
                
        except Exception as e:
            print(f"[whisper] Translation failed for sentence: {e}, keeping original")
            translated_words.extend(sent["words"])
    
    return translated_words if translated_words else words


def calculate_total_language_weight(segments_info: List[Dict]) -> Tuple[str, float]:
    """
    Calculate total language weight from multiple segments.
    
    Args:
        segments_info: List of dicts with "language" and "language_probability" keys
    
    Returns:
        Tuple of (dominant_language, total_weight)
        English has priority if weights are equal
    """
    lang_weights = {"en": 0.0, "nl": 0.0}
    lang_counts = {"en": 0, "nl": 0}
    
    for seg_info in segments_info:
        lang = seg_info.get("language", "unknown")
        prob = seg_info.get("language_probability", 0.0)
        
        if lang == "en":
            lang_weights["en"] += prob
            lang_counts["en"] += 1
        elif lang == "nl":
            lang_weights["nl"] += prob
            lang_counts["nl"] += 1
    
    # Calculate average weights
    if lang_counts["en"] > 0:
        lang_weights["en"] /= lang_counts["en"]
    if lang_counts["nl"] > 0:
        lang_weights["nl"] /= lang_counts["nl"]
    
    # English has priority if equal
    if lang_weights["en"] >= lang_weights["nl"]:
        return ("en", lang_weights["en"])
    else:
        return ("nl", lang_weights["nl"])


def extract_whisper_words(audio_path: Path, language: Optional[str] = None, translate_to: Optional[str] = None) -> Tuple[List[Dict], Optional[Dict]]:
    """
    Extract word-level timestamps using Whisper.
    
    Args:
        audio_path: Path to audio file
        language: Language code ("en", "nl", "nl,en" for multilingual, or None for auto-detect)
                  For multilingual mode, will detect dominant language per segment and use that.
        translate_to: If set (e.g., "en"), translate transcriptions to this language.
                      Only translates if detected language is different from translate_to.
    
    Returns:
        Tuple of (words_list, language_info)
        words_list: [{"text": str, "start": float, "end": float}]
        language_info: {"language": str, "language_probability": float} or None
    """
    try:
        model = get_whisper_model()
    except Exception as e:
        print(f"[whisper] Could not load model: {e}")
        return ([], None)
    
    # Determine language and prompt based on input
    is_multilingual = False
    target_languages = []
    should_translate = False  # Initialize translation flag
    
    if language is None or language == "auto":
        # Auto-detect: let Whisper detect the language
        whisper_lang = None
        prompt = "This is a natural conversation between multiple speakers."
    elif language == "nl,en" or language == "en,nl" or language == "multilingual":
        # Multilingual (Dutch + English): detect dominant language per segment for transcription
        # Translation will happen at the end based on total weight
        is_multilingual = True
        target_languages = ["nl", "en"]
        # First detect the dominant language for this segment (for transcription only, no translation yet)
        detected_lang, lang_prob = detect_language_weighted(audio_path, target_languages)
        whisper_lang = detected_lang
        
        # No translation during transcription - we'll translate everything at the end
        should_translate = False
        
        if detected_lang == "nl":
            prompt = "Dit is een natuurlijk gesprek tussen meerdere sprekers in het Nederlands. Sprekers kunnen tussen talen wisselen."
        else:
            prompt = "This is a natural conversation between multiple speakers in English. Speakers may switch between languages."
        print(f"[whisper] Multilingual mode: detected dominant language={detected_lang} (confidence={lang_prob:.3f}) - will translate at end based on total weight")
    elif language == "nl":
        whisper_lang = "nl"
        prompt = "Dit is een natuurlijk gesprek tussen meerdere sprekers in het Nederlands."
    elif language == "en":
        whisper_lang = "en"
        prompt = "This is a natural conversation between multiple speakers in English."
    else:
        # Use provided language code
        whisper_lang = language
        prompt = f"This is a natural conversation between multiple speakers in {language}."
    
    try:
        # BALANCE: speed + accuracy + preserve content
        # Good beam_size for accuracy without being too slow
        try:
            # Always transcribe (no translation during transcription - will translate at end)
            segments, info = model.transcribe(
                str(audio_path),
                task="transcribe",  # Always transcribe, translation happens at end
                word_timestamps=True,
                beam_size=5,            # Reasonable for speed and accuracy
                best_of=5,              # Reasonable number of runs
                temperature=0.0,        # Deterministic - consistent results
                patience=1.0,           # Reasonable patience for speed
                length_penalty=1.0,     # Neutral length penalty
                suppress_blank=True,    # Suppress blank tokens
                suppress_tokens=[-1],   # Suppress special tokens
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=150,  # Good balance
                    threshold=0.35,                # Good balance
                ),
                condition_on_previous_text=True,
                initial_prompt=prompt,
                language=whisper_lang,  # None for auto-detect, or specific language
                compression_ratio_threshold=2.4,  # Less aggressive - preserve more content
                log_prob_threshold=-1.2,  # Lower threshold - preserve more words
                no_speech_threshold=0.6,  # Reasonable threshold
                repetition_penalty=1.1,   # Less aggressive
                no_repeat_ngram_size=2,   # Less aggressive
            )
            
            # Log quality metrics
            detected_lang = getattr(info, 'language', 'unknown')
            lang_prob = getattr(info, 'language_probability', 0.0)
            avg_logprob = getattr(info, 'avg_logprob', -1.0)
            comp_ratio = getattr(info, 'compression_ratio', 1.0)
            print(f"[whisper] Detected language: {detected_lang}, lang_prob={lang_prob:.3f}, avg_logprob={avg_logprob:.3f}, comp_ratio={comp_ratio:.2f}")
            
        except Exception as e:
            print(f"[whisper] Primary config failed ({e}), using fallback...")
            # Fallback with basic parameters
            segments, info = model.transcribe(
                str(audio_path),
                task="transcribe",  # Always transcribe, translation happens at end
                word_timestamps=True,
                beam_size=5,
                best_of=5,
                temperature=0.0,
                patience=1.0,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=150, threshold=0.35),
                condition_on_previous_text=True,
                initial_prompt=prompt,
                language=whisper_lang,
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
                word_text = re.sub(r'[^\w\s.,!?;:\'"()\-À-ÿ]', '', word_text, flags=re.UNICODE)
                word_text = word_text.strip()
                
                # Skip if there are no normal letters
                if not word_text or not re.search(r'[a-zA-ZÀ-ÿ]', word_text):
                    continue
                
                words.append({
                    "text": word_text,
                    "start": float(w.start),
                    "end": float(w.end),
                })
        
        words.sort(key=lambda x: x["start"])
        print(f"[whisper] Extracted {len(words)} words from {audio_path.name}")
        
        # Return language info for multilingual mode
        language_info = None
        if is_multilingual:
            detected_lang = getattr(info, 'language', 'unknown')
            lang_prob = getattr(info, 'language_probability', 0.0)
            language_info = {
                "language": detected_lang,
                "language_probability": lang_prob
            }
        
        return (words, language_info)
        
    except Exception as e:
        print(f"[whisper] Error transcribing {audio_path.name}: {e}")
        return ([], None)

