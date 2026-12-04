#!/usr/bin/env python3
# analyze_dialogue_sentiment.py
#
# - Analyze transcripts from ./transcripts for dialogue sentiment
# - Detect emotions: neutral, confused, happy, sad, angry, excited, etc.
# - Use transformers sentiment analysis models
# - Export results to ./sentiment_analysis/

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import pipeline

try:
    from model_loader import prepare_model_for_pipeline  # type: ignore
except ImportError:  # pragma: no cover - optional helper
    prepare_model_for_pipeline = None  # type: ignore

TRANSCRIPTS_DIR = Path("/opt/dagster/app/transcripts")
SENTIMENT_DIR = Path("/opt/dagster/app/sentiment_analysis")

# Sentiment analysis models (English and Dutch)
SENTIMENT_MODELS = {
    "en": [
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "nlptown/bert-base-multilingual-uncased-sentiment",
        "ProsusAI/finbert",
    ],
    "nl": [
        "nlptown/bert-base-multilingual-uncased-sentiment",
        "pdelobelle/robbert-v2-dutch-base",
    ],
}

# Emotion detection models
EMOTION_MODELS = [
    "j-hartmann/emotion-english-distilroberta-base",
    "SamLowe/roberta-base-go_emotions",
    "joeddav/distilbert-base-uncased-go_emotions-student",
    "bhadresh-savani/distilbert-base-uncased-emotion",
    "j-hartmann/emotion-robust",
    "monologg/koelectra-base-v3-discriminator",
]
MAX_EMOTION_MODELS = 4
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
ZERO_SHOT_WEIGHT = 0.85
LEXICON_BONUS = 0.18
LEXICON_BONUS_CAP = 0.45

# Custom emotion categories for dialogue
DIALOGUE_EMOTIONS = {
    "neutral": ["neutral", "calm", "peaceful", "steady", "composed"],
    "confused": ["confused", "uncertain", "puzzled", "unsure", "mixed", "doubtful"],
    "happy": [
        "happy",
        "joyful",
        "cheerful",
        "excited",
        "enthusiastic",
        "delighted",
        "pleased",
        "content",
    ],
    "sad": [
        "sad",
        "disappointed",
        "melancholy",
        "down",
        "sorrowful",
        "depressed",
        "tearful",
    ],
    "angry": ["angry", "frustrated", "annoyed", "irritated", "furious", "outraged"],
    "worried": [
        "worried",
        "anxious",
        "concerned",
        "nervous",
        "stressed",
        "tense",
        "uneasy",
    ],
    "confident": [
        "confident",
        "certain",
        "assured",
        "decisive",
        "determined",
        "strong",
    ],
    "curious": ["curious", "inquisitive", "interested", "questioning", "intrigued"],
    "surprised": ["surprised", "astonished", "amazed", "shocked", "startled"],
    "disgusted": ["disgusted", "revolted", "repulsed", "grossed", "nauseated"],
    "hopeful": ["hopeful", "optimistic", "encouraged", "positive", "reassured"],
    "grateful": ["grateful", "thankful", "appreciative", "blessed"],
    "empathetic": [
        "empathetic",
        "sympathetic",
        "compassionate",
        "caring",
        "supportive",
    ],
    "motivated": ["motivated", "driven", "energized", "inspired"],
    "relieved": ["relieved", "comforted", "reassured", "lightened"],
    "bored": ["bored", "disengaged", "tired", "uninterested"],
    "conflicted": ["conflicted", "mixed feelings", "ambivalent", "torn"],
}

# Map raw model labels to dialogue emotions for richer coverage
MODEL_EMOTION_LABEL_MAP: Dict[str, List[str]] = {
    # GoEmotions / multilingual labels
    "admiration": ["grateful", "happy", "hopeful"],
    "amusement": ["happy", "motivated"],
    "anger": ["angry"],
    "annoyance": ["angry"],
    "approval": ["confident", "hopeful"],
    "caring": ["empathetic", "hopeful"],
    "confusion": ["confused"],
    "curiosity": ["curious"],
    "desire": ["motivated", "hopeful"],
    "disappointment": ["sad", "conflicted"],
    "disapproval": ["angry", "conflicted"],
    "disgust": ["disgusted"],
    "embarrassment": ["sad", "confused"],
    "excitement": ["happy", "motivated"],
    "fear": ["worried"],
    "gratitude": ["grateful", "happy"],
    "grief": ["sad", "empathetic"],
    "joy": ["happy"],
    "love": ["happy", "grateful"],
    "nervousness": ["worried"],
    "optimism": ["hopeful", "happy"],
    "pride": ["confident", "happy"],
    "realization": ["curious", "confident"],
    "relief": ["relieved", "happy"],
    "remorse": ["sad", "empathetic"],
    "sadness": ["sad"],
    "surprise": ["surprised"],
    "neutral": ["neutral"],
    "boredom": ["bored"],
    "calmness": ["neutral"],
    "frustration": ["angry", "worried"],
    "hope": ["hopeful"],
    "inspiration": ["motivated", "hopeful"],
    "humiliation": ["sad", "conflicted"],
    "loneliness": ["sad"],
    "serenity": ["neutral", "relieved"],
    "tiredness": ["bored", "sad"],
    "politeness": ["grateful", "empathetic"],
    "focus": ["confident", "motivated"],
}


# --------------------------------------------------------------------------- #
# Pipeline output normalisation
# --------------------------------------------------------------------------- #
def normalize_pipeline_scores(raw: Any) -> List[Dict[str, float]]:
    """
    Convert various Hugging Face pipeline outputs into a list of {label, score}.
    """
    if raw is None:
        return []

    if isinstance(raw, list):
        if not raw:
            return []
        if isinstance(raw[0], list):
            return normalize_pipeline_scores(raw[0])
        normalised: List[Dict[str, float]] = []
        for item in raw:
            if isinstance(item, dict):
                label = item.get("label")
                score = item.get("score")
                if label is not None and score is not None:
                    try:
                        normalised.append({"label": str(label), "score": float(score)})
                    except (TypeError, ValueError):
                        continue
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                label, score = item[0], item[1]
                try:
                    normalised.append({"label": str(label), "score": float(score)})
                except (TypeError, ValueError):
                    continue
        return normalised

    if isinstance(raw, dict):
        if "labels" in raw and ("scores" in raw or "values" in raw):
            scores_key = "scores" if "scores" in raw else "values"
            labels = raw.get("labels", [])
            scores = raw.get(scores_key, [])
            normalised = []
            for label, score in zip(labels, scores):
                try:
                    normalised.append({"label": str(label), "score": float(score)})
                except (TypeError, ValueError):
                    continue
            return normalised
        if "label" in raw and "score" in raw:
            try:
                return [{"label": str(raw["label"]), "score": float(raw["score"])}]
            except (TypeError, ValueError):
                return []

    return []


# --------------------------------------------------------------------------- #

# Question detection patterns (improved)
QUESTION_PATTERNS = [
    r"\?",  # Direct question marks
    r"\b(what|how|why|when|where|who|which|can|could|would|should|do|does|did|is|are|was|were|will|have|has|had)\b",
    r"\b(please|could you|can you|would you|should we|shall we)\b",
    r"\b(what if|how about|what about|why not|why don\'t)\b",
    r"\b(do you think|do you know|do you have|do you want|do you need)\b",
    r"\b(any idea|any thoughts|your opinion|your view|what do you)\b",
    r"\b(how do you|how can we|how should we|how would you)\b",
    r"\b(are you|aren\'t you|isn\'t it|don\'t you|won\'t you)\b",
]

# Action item patterns (improved)
ACTION_PATTERNS = [
    r"\b(need to|have to|must|should|will|going to|plan to|intend to)\b",
    r"\b(action item|todo|task|follow up|next step|deadline|due)\b",
    r"\b(assign|responsible|owner|lead|handle|manage|coordinate)\b",
    r"\b(meeting|call|email|review|check|update|report|present)\b",
    r"\b(by|before|until|next week|tomorrow|this week|end of)\b",
    r"\b(implement|develop|create|build|design|test|deploy)\b",
    r"\b(resolve|fix|solve|address|tackle|deal with)\b",
    r"\b(ensure|make sure|verify|confirm|validate)\b",
    r"\b(complete|finish|deliver|submit|send|provide)\b",
]

# Topic extraction keywords (expanded)
TOPIC_KEYWORDS = {
    "budget": [
        "budget",
        "cost",
        "price",
        "money",
        "financial",
        "expense",
        "revenue",
        "funding",
        "investment",
    ],
    "project": [
        "project",
        "task",
        "milestone",
        "deliverable",
        "timeline",
        "deadline",
        "scope",
        "requirements",
    ],
    "team": [
        "team",
        "staff",
        "employee",
        "hire",
        "recruit",
        "personnel",
        "member",
        "colleague",
    ],
    "technology": [
        "tech",
        "software",
        "system",
        "platform",
        "tool",
        "app",
        "digital",
        "IT",
        "database",
    ],
    "meeting": [
        "meeting",
        "call",
        "discussion",
        "agenda",
        "minutes",
        "conference",
        "session",
    ],
    "customer": [
        "customer",
        "client",
        "user",
        "customer service",
        "support",
        "feedback",
        "satisfaction",
    ],
    "product": [
        "product",
        "feature",
        "development",
        "launch",
        "release",
        "version",
        "update",
    ],
    "strategy": [
        "strategy",
        "plan",
        "goal",
        "objective",
        "vision",
        "mission",
        "roadmap",
    ],
    "problem": [
        "problem",
        "issue",
        "bug",
        "error",
        "challenge",
        "difficulty",
        "obstacle",
    ],
    "solution": [
        "solution",
        "fix",
        "resolve",
        "improve",
        "optimize",
        "enhance",
        "upgrade",
    ],
    "communication": [
        "communication",
        "email",
        "message",
        "notification",
        "update",
        "report",
    ],
    "quality": [
        "quality",
        "standard",
        "performance",
        "efficiency",
        "effectiveness",
        "metrics",
    ],
    "security": ["security", "safety", "protection", "privacy", "compliance", "risk"],
    "training": ["training", "education", "learning", "skill", "knowledge", "workshop"],
}


# ---------- Helper functions ----------
def detect_lang_from_text(text: str) -> str:
    """Detect language of text"""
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
        "toch",
        "misschien",
        "ik",
        "jij",
        "u",
        "ben",
        "is",
        "zijn",
        "hebt",
        "heeft",
    }
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]+", text.lower())]
    if not words:
        return "en"
    hits = sum(1 for w in words if w in nl_words)
    return "nl" if (hits / max(1, len(words))) >= 0.33 else "en"


def hms(sec: float) -> str:
    """Format time as HH:MM:SS"""
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def load_transcript(path: Path) -> Dict[str, Any]:
    """Load transcript from JSON or TXT file"""
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = data.get("segments", [])
        return {"base": path.stem, "segments": segments}
    else:
        raw = path.read_text(encoding="utf-8")
        segs = []
        for i, ln in enumerate(raw.splitlines()):
            ln = ln.strip()
            if not ln:
                continue
            # Parse [HH:MM:SS] format
            time_match = re.match(r"\[(\d{2}:\d{2}:\d{2}(?:\.\d{3})?)\]\s*(.+)", ln)
            if time_match:
                time_str, text = time_match.groups()
                # Convert time to seconds
                parts = time_str.split(":")
                seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                segs.append({"start": seconds, "end": seconds + 1, "text": text})
            else:
                segs.append({"start": float(i), "end": float(i + 1), "text": ln})
        return {"base": path.stem, "segments": segs}


def find_transcripts() -> List[Path]:
    """Find all transcript files"""
    if not TRANSCRIPTS_DIR.exists():
        raise FileNotFoundError(f"Transcripts folder not found: {TRANSCRIPTS_DIR}")

    files = list(TRANSCRIPTS_DIR.rglob("*.json")) + list(TRANSCRIPTS_DIR.rglob("*.txt"))
    if not files:
        raise FileNotFoundError("No transcript files found in ./transcripts")

    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


# ---------- GPU/CPU Detection ----------
def check_gpu_status():
    """Check and display GPU status"""
    print("\n" + "=" * 60)
    print("SYSTEM STATUS CHECK")
    print("=" * 60)

    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {'YES' if cuda_available else 'NO'}")

    if cuda_available:
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Count: {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")

        # Check current GPU memory
        try:
            current_memory = torch.cuda.memory_allocated() / (1024**3)
            max_memory = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"GPU Memory Used: {current_memory:.2f} GB")
            print(f"GPU Memory Peak: {max_memory:.2f} GB")
        except Exception:
            print("GPU Memory: Unable to check")
    else:
        print("Running on CPU only")

    print("=" * 60 + "\n")


def monitor_memory():
    """Monitor and display current memory usage"""
    if torch.cuda.is_available():
        try:
            current = torch.cuda.memory_allocated() / (1024**3)
            peak = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"[memory] GPU: {current:.2f} GB (peak: {peak:.2f} GB)")
        except Exception:
            pass

    import psutil

    try:
        cpu_memory = psutil.virtual_memory()
        print(
            f"[memory] RAM: {cpu_memory.percent:.1f}% used ({cpu_memory.used/(1024**3):.1f} GB)"
        )
    except Exception:
        pass


# ---------- Sentiment Analysis Pipeline ----------
# Cache for model validation
_model_cache = {}
_zero_shot_cache: Dict[str, Tuple[Any, str]] = {}


def validate_pipeline(pipe, test_text: str = "Test sentence.") -> bool:
    """Validate pipeline works correctly"""
    try:
        result = pipe(test_text)
        return result is not None and len(result) > 0
    except Exception:
        return False


def setup_sentiment_pipeline(lang: str = "en", force_cpu: bool = False):
    """Setup sentiment analysis pipeline - optimized with better model checks"""
    models = SENTIMENT_MODELS.get(lang, SENTIMENT_MODELS["en"])
    device_key = "gpu" if (torch.cuda.is_available() and not force_cpu) else "cpu"
    cache_key = f"sentiment_{lang}_{device_key}"

    # Check cache first
    if cache_key in _model_cache:
        pipe, model_name = _model_cache[cache_key]
        if validate_pipeline(pipe):
            print(
                f"[sentiment] Using cached model: {model_name} on {device_key.upper()}"
            )
            return pipe, model_name
        else:
            # Remove invalid cache
            del _model_cache[cache_key]

    # Try GPU first if available and not forced to CPU
    if torch.cuda.is_available() and not force_cpu:
        print(f"[sentiment] CUDA available, trying GPU first...")
        for model_name in models:
            try:
                local_snapshot = None
                if prepare_model_for_pipeline:
                    try:
                        print(f"[sentiment] Preparing snapshot for {model_name}...")
                        local_snapshot = prepare_model_for_pipeline(model_name)
                    except Exception as snap_err:
                        print(
                            f"[warn] Snapshot prefetch failed for {model_name}: {snap_err}. Using direct load."
                        )
                print(f"[sentiment] Loading {model_name} on GPU...")
                pipe = pipeline(
                    "sentiment-analysis",
                    model=str(local_snapshot) if local_snapshot else model_name,
                    tokenizer=str(local_snapshot) if local_snapshot else model_name,
                    device=0,  # GPU
                    top_k=None,
                    batch_size=16,  # Batch processing
                    truncation=True,
                    max_length=512,
                )
                # Validate pipeline
                if validate_pipeline(pipe):
                    print(f"[sentiment] ✓ Loaded {model_name} on GPU")
                    _model_cache[cache_key] = (pipe, model_name)
                    return pipe, model_name
                else:
                    print(f"[sentiment] ✗ Validation failed for {model_name} on GPU")
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
            except Exception as e:
                print(
                    f"[sentiment] ✗ Failed to load {model_name} on GPU: {str(e)[:100]}"
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
    elif force_cpu:
        print(f"[sentiment] CPU-only mode requested, skipping GPU...")

    # Fallback to CPU
    print(f"[sentiment] Falling back to CPU...")
    for model_name in models:
        try:
            local_snapshot = None
            if prepare_model_for_pipeline:
                try:
                    print(f"[sentiment] Preparing snapshot for {model_name}...")
                    local_snapshot = prepare_model_for_pipeline(model_name)
                except Exception as snap_err:
                    print(
                        f"[warn] Snapshot prefetch failed for {model_name}: {snap_err}. Using direct load."
                    )
            print(f"[sentiment] Loading {model_name} on CPU...")
            pipe = pipeline(
                "sentiment-analysis",
                model=str(local_snapshot) if local_snapshot else model_name,
                tokenizer=str(local_snapshot) if local_snapshot else model_name,
                device=-1,  # CPU
                top_k=None,
                batch_size=8,  # Smaller batch for CPU
                truncation=True,
                max_length=512,
            )
            # Validate pipeline
            if validate_pipeline(pipe):
                print(f"[sentiment] ✓ Loaded {model_name} on CPU")
                _model_cache[cache_key] = (pipe, model_name)
                return pipe, model_name
            else:
                print(f"[sentiment] ✗ Validation failed for {model_name} on CPU")
        except Exception as e:
            print(f"[sentiment] ✗ Failed to load {model_name} on CPU: {str(e)[:100]}")
            continue

    raise RuntimeError("Could not load any sentiment analysis model on GPU or CPU")


class EnsembleEmotionPipeline:
    """Combine multiple emotion models into a single callable pipeline."""

    def __init__(self, pipes: List[Any], model_names: List[str]):
        self.pipes = pipes
        self.model_names = model_names

    def __call__(self, inputs: Any):
        single_input = isinstance(inputs, str)
        texts = [inputs] if single_input else list(inputs)

        if not texts:
            return [] if not single_input else []

        aggregated_scores = [defaultdict(float) for _ in texts]

        for pipe in self.pipes:
            try:
                raw_outputs = pipe(texts if len(texts) > 1 else texts[0])
            except Exception as e:
                print(
                    f"[emotion] Warning: ensemble member failed to run ({e}). Skipping."
                )
                continue

            if len(texts) == 1:
                raw_outputs = [raw_outputs]

            for idx, raw in enumerate(raw_outputs):
                norm = normalize_pipeline_scores(raw)
                for item in norm:
                    label = str(item.get("label", "")).lower()
                    score = float(item.get("score", 0.0) or 0.0)
                    aggregated_scores[idx][label] += score

        final_outputs = []
        for score_dict in aggregated_scores:
            if not score_dict:
                final_outputs.append([])
                continue
            total = sum(score_dict.values()) or 1.0
            entries = [
                {"label": label, "score": value / total}
                for label, value in score_dict.items()
            ]
            entries.sort(key=lambda x: x["score"], reverse=True)
            final_outputs.append(entries)

        return final_outputs[0] if single_input else final_outputs

    def get_model_signature(self) -> str:
        return "+".join(self.model_names)


def setup_emotion_pipeline(force_cpu: bool = False):
    """Setup emotion detection pipeline - optimized with better model checks"""
    device_key = "gpu" if (torch.cuda.is_available() and not force_cpu) else "cpu"
    cache_key = f"emotion_{device_key}"

    # Check cache first
    if cache_key in _model_cache:
        pipe, model_name = _model_cache[cache_key]
        if validate_pipeline(pipe, "I am happy today."):
            print(
                f"[emotion] Using cached model(s): {model_name} on {device_key.upper()}"
            )
            return pipe, model_name
        else:
            del _model_cache[cache_key]

    devices_to_try = []
    if torch.cuda.is_available() and not force_cpu:
        devices_to_try.append(("GPU", 0, 16))
    else:
        if torch.cuda.is_available():
            print(f"[emotion] GPU available but CPU-only mode requested.")
    devices_to_try.append(("CPU", -1, 8))

    loaded_pipes: List[Any] = []
    used_models: List[str] = []

    for device_label, device_id, batch_size in devices_to_try:
        print(f"[emotion] Trying to load models on {device_label}...")
        for model_name in EMOTION_MODELS:
            if model_name in used_models or len(loaded_pipes) >= MAX_EMOTION_MODELS:
                continue
            try:
                local_snapshot = None
                if prepare_model_for_pipeline:
                    try:
                        print(f"[emotion] Preparing snapshot for {model_name}...")
                        local_snapshot = prepare_model_for_pipeline(model_name)
                    except Exception as snap_err:
                        print(
                            f"[warn] Snapshot prefetch failed for {model_name}: {snap_err}. Using direct load."
                        )
                print(f"[emotion] Loading {model_name} on {device_label}...")
                pipe = pipeline(
                    "text-classification",
                    model=str(local_snapshot) if local_snapshot else model_name,
                    tokenizer=str(local_snapshot) if local_snapshot else model_name,
                    device=device_id,
                    top_k=None,
                    batch_size=batch_size,
                    truncation=True,
                    max_length=512,
                )
                if validate_pipeline(pipe, "I am happy today."):
                    print(f"[emotion] ✓ Loaded {model_name} on {device_label}")
                    loaded_pipes.append(pipe)
                    used_models.append(model_name)
                else:
                    print(
                        f"[emotion] ✗ Validation failed for {model_name} on {device_label}"
                    )
                    if device_id >= 0:
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
            except Exception as e:
                print(
                    f"[emotion] ✗ Failed to load {model_name} on {device_label}: {str(e)[:120]}"
                )
                if device_id >= 0:
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                continue
        if loaded_pipes and len(loaded_pipes) >= 1:
            break

    if not loaded_pipes:
        raise RuntimeError(
            "Could not load any emotion detection models on available devices"
        )

    ensemble = EnsembleEmotionPipeline(loaded_pipes, used_models)
    signature = ensemble.get_model_signature()
    print(f"[emotion] ✓ Assembled ensemble: {signature}")
    _model_cache[cache_key] = (ensemble, signature)
    return ensemble, signature

    # Fallback to basic sentiment if emotion models fail
    print("[emotion] All emotion models failed, falling back to sentiment analysis")
    return None, None


def setup_zero_shot_pipeline(force_cpu: bool = False):
    """Load zero-shot classifier for fallback emotion detection."""
    cache_key = (
        "zero_shot_cpu"
        if (force_cpu or not torch.cuda.is_available())
        else "zero_shot_gpu"
    )
    if cache_key in _zero_shot_cache:
        pipe, model_name = _zero_shot_cache[cache_key]
        if validate_pipeline(pipe, "I feel excited about this project."):
            print(
                f"[emotion-zero-shot] Using cached model: {model_name} ({cache_key.split('_')[-1].upper()})"
            )
            return pipe, model_name
        else:
            del _zero_shot_cache[cache_key]

    device = -1
    device_label = "CPU"
    if torch.cuda.is_available() and not force_cpu:
        device = 0
        device_label = "GPU"

    try:
        local_snapshot = None
        if prepare_model_for_pipeline:
            try:
                print(
                    f"[emotion-zero-shot] Preparing snapshot for {ZERO_SHOT_MODEL}..."
                )
                local_snapshot = prepare_model_for_pipeline(ZERO_SHOT_MODEL)
            except Exception as snap_err:
                print(
                    f"[warn] Zero-shot snapshot prefetch failed: {snap_err}. Using direct load."
                )
        print(f"[emotion-zero-shot] Loading {ZERO_SHOT_MODEL} on {device_label}...")
        pipe = pipeline(
            "zero-shot-classification",
            model=str(local_snapshot) if local_snapshot else ZERO_SHOT_MODEL,
            tokenizer=str(local_snapshot) if local_snapshot else ZERO_SHOT_MODEL,
            device=device,
            truncation=True,
        )
        if validate_pipeline(pipe, "I feel thrilled and grateful today."):
            print(f"[emotion-zero-shot] ✓ Loaded {ZERO_SHOT_MODEL} on {device_label}")
            _zero_shot_cache[cache_key] = (pipe, ZERO_SHOT_MODEL)
            return pipe, ZERO_SHOT_MODEL
        else:
            print(
                f"[emotion-zero-shot] ✗ Validation failed for {ZERO_SHOT_MODEL} on {device_label}"
            )
    except Exception as e:
        print(f"[emotion-zero-shot] ✗ Failed to load {ZERO_SHOT_MODEL}: {str(e)[:120]}")

    return None, ""


def analyze_sentiment(text: str, sentiment_pipe, emotion_pipe=None) -> Dict[str, Any]:
    """Analyze sentiment and emotion of text - returns multiple emotions"""
    results = {
        "text": text,
        "sentiment": {},
        "emotion": {},
        "dialogue_emotions": [],  # Changed to list for multiple emotions
        "primary_emotion": "neutral",  # Keep primary for backward compatibility
    }

    # Sentiment analysis
    try:
        sentiment_results = sentiment_pipe(text)
        all_sentiments = normalize_pipeline_scores(sentiment_results)
        if all_sentiments:
            all_sentiments.sort(key=lambda x: x["score"], reverse=True)
            best_sentiment = all_sentiments[0]
            results["sentiment"] = {
                "label": best_sentiment["label"],
                "score": best_sentiment["score"],
                "all_scores": all_sentiments,
                "top_3": all_sentiments[:3],  # Top 3 sentiments
            }
        else:
            # Fallback if no results
            results["sentiment"] = {
                "label": "neutral",
                "score": 0.5,
                "all_scores": [],
                "top_3": [],
            }
    except Exception as e:
        print(f"[sentiment] Error analyzing: {e}")
        # Fallback on error
        results["sentiment"] = {
            "label": "neutral",
            "score": 0.5,
            "all_scores": [],
            "top_3": [],
        }

    # Emotion analysis - get multiple emotions
    if emotion_pipe:
        try:
            emotion_results = emotion_pipe(text)
            all_emotions = normalize_pipeline_scores(emotion_results)
            if all_emotions:
                all_emotions.sort(key=lambda x: x["score"], reverse=True)
                best_emotion = all_emotions[0]
                threshold = 0.05
                top_emotions = [e for e in all_emotions if e["score"] >= threshold][
                    :8
                ]  # expanded list
                results["emotion"] = {
                    "label": best_emotion["label"],
                    "score": best_emotion["score"],
                    "all_scores": all_emotions,
                    "top_emotions": top_emotions,  # Multiple emotions with scores
                }
        except Exception as e:
            print(f"[emotion] Error analyzing: {e}")
    else:
        # Even without emotion model, create empty structure for consistency
        results["emotion"] = {
            "label": "",
            "score": 0,
            "all_scores": [],
            "top_emotions": [],
        }

    # Map to multiple dialogue emotions
    dialogue_emotions, emotion_vector = map_to_multiple_dialogue_emotions(
        results.get("sentiment", {}), results.get("emotion", {}), None, text
    )
    results["dialogue_emotions"] = dialogue_emotions
    results["emotion_vector"] = emotion_vector

    # Set primary emotion (highest scoring or first)
    if dialogue_emotions:
        results["primary_emotion"] = dialogue_emotions[0].get("emotion", "neutral")
    else:
        results["primary_emotion"] = "neutral"

    # Keep backward compatibility
    results["dialogue_emotion"] = results["primary_emotion"]

    return results


# Pre-compiled emotion keyword mappings for performance
_emotion_keyword_map = {}
for emotion, keywords in DIALOGUE_EMOTIONS.items():
    for keyword in keywords:
        if keyword not in _emotion_keyword_map:
            _emotion_keyword_map[keyword] = []
        _emotion_keyword_map[keyword].append(emotion)


def map_to_multiple_dialogue_emotions(
    sentiment_data: Dict,
    emotion_data: Dict,
    zero_shot_data: Optional[Dict] = None,
    raw_text: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Map sentiment/emotion labels to dialogue emotions; return list plus full normalized vector."""
    emotion_scores: Dict[str, float] = {}

    sentiment_label = str(sentiment_data.get("label", "")).lower()
    sentiment_score = float(sentiment_data.get("score", 0.0) or 0.0)
    all_sentiment_scores = sentiment_data.get("all_scores", [])

    top_emotions = emotion_data.get("top_emotions", [])
    emotion_label = str(emotion_data.get("label", "")).lower()
    emotion_score = float(emotion_data.get("score", 0.0) or 0.0)

    if all_sentiment_scores:
        for sent in all_sentiment_scores[:15]:
            sent_label = str(sent.get("label", "")).lower()
            sent_score = float(sent.get("score", 0.0) or 0.0)
            if "positive" in sent_label or "pos" in sent_label:
                emotion_scores["happy"] = emotion_scores.get("happy", 0.0) + (
                    sent_score * 0.85
                )
            elif "negative" in sent_label or "neg" in sent_label:
                emotion_scores["sad"] = emotion_scores.get("sad", 0.0) + (
                    sent_score * 0.85
                )
            elif "neutral" in sent_label:
                emotion_scores["neutral"] = emotion_scores.get("neutral", 0.0) + (
                    sent_score * 0.7
                )

    if top_emotions:
        for emo in top_emotions[:15]:
            emo_label = str(emo.get("label", "")).lower()
            emo_score = float(emo.get("score", 0.0) or 0.0)
            mapped_dialogue = MODEL_EMOTION_LABEL_MAP.get(emo_label, [])
            if mapped_dialogue:
                for emotion in mapped_dialogue:
                    emotion_scores[emotion] = emotion_scores.get(emotion, 0.0) + (
                        emo_score * 0.9
                    )
                continue
            for keyword, emotions in _emotion_keyword_map.items():
                if keyword in emo_label:
                    for emotion in emotions:
                        emotion_scores[emotion] = emotion_scores.get(emotion, 0.0) + (
                            emo_score * 0.9
                        )
                    break

    # Zero-shot reinforcement on custom labels
    if zero_shot_data:
        labels = (
            zero_shot_data.get("labels") or zero_shot_data.get("classifications") or []
        )
        scores = zero_shot_data.get("scores") or zero_shot_data.get("values") or []
        for label, score in zip(labels, scores):
            emo = str(label).lower()
            if emo in DIALOGUE_EMOTIONS:
                emotion_scores[emo] = emotion_scores.get(emo, 0.0) + (
                    float(score) * ZERO_SHOT_WEIGHT
                )

    all_labels = [sentiment_label, emotion_label] + [
        str(e.get("label", "")).lower() for e in top_emotions[:5]
    ]
    combined = " ".join(filter(None, all_labels))

    if (
        "positive" in combined
        or "happy" in combined
        or "joy" in combined
        or "joyful" in combined
        or "delight" in combined
    ):
        emotion_scores["happy"] = emotion_scores.get("happy", 0.0) + (
            sentiment_score if "positive" in sentiment_label else 0.6
        )
    if (
        "negative" in combined
        or "sad" in combined
        or "sorrow" in combined
        or "disappointed" in combined
        or "depressed" in combined
    ):
        emotion_scores["sad"] = emotion_scores.get("sad", 0.0) + (
            sentiment_score if "negative" in sentiment_label else 0.6
        )
    if (
        "anger" in combined
        or "angry" in combined
        or "frustrated" in combined
        or "annoyed" in combined
        or "irritated" in combined
    ):
        emotion_scores["angry"] = emotion_scores.get("angry", 0.0) + (
            emotion_score if emotion_label else 0.6
        )
    if (
        "confused" in combined
        or "uncertain" in combined
        or "puzzled" in combined
        or "ambivalent" in combined
    ):
        emotion_scores["confused"] = emotion_scores.get("confused", 0.0) + 0.5
    if "excited" in combined or "enthusiasm" in combined or "enthusiastic" in combined:
        emotion_scores["happy"] = emotion_scores.get("happy", 0.0) + (
            emotion_score if emotion_label else 0.65
        )
    if any(
        word in combined
        for word in [
            "worried",
            "anxious",
            "fear",
            "nervous",
            "concerned",
            "stressed",
            "tense",
        ]
    ):
        emotion_scores["worried"] = emotion_scores.get("worried", 0.0) + (
            emotion_score if emotion_label else 0.6
        )
    if any(
        word in combined
        for word in ["confident", "certain", "assured", "decisive", "strong"]
    ):
        emotion_scores["confident"] = emotion_scores.get("confident", 0.0) + 0.55
    if any(
        word in combined
        for word in ["curious", "interest", "inquisitive", "questioning", "intrigued"]
    ):
        emotion_scores["curious"] = emotion_scores.get("curious", 0.0) + 0.5
    if any(word in combined for word in ["calm", "peaceful"]):
        emotion_scores["neutral"] = emotion_scores.get("neutral", 0.0) + 0.6
    if any(
        word in combined
        for word in ["surprised", "astonished", "amazed", "shocked", "startled", "wow"]
    ):
        emotion_scores["surprised"] = emotion_scores.get("surprised", 0.0) + max(
            emotion_score, sentiment_score
        )
    if any(
        word in combined
        for word in ["disgusted", "revolted", "gross", "nauseated", "repulsed"]
    ):
        emotion_scores["disgusted"] = emotion_scores.get("disgusted", 0.0) + max(
            emotion_score, 0.6
        )
    if any(
        word in combined
        for word in ["hopeful", "optimistic", "encouraged", "positive", "uplifted"]
    ):
        emotion_scores["hopeful"] = emotion_scores.get("hopeful", 0.0) + max(
            emotion_score, sentiment_score
        )
    if any(
        word in combined for word in ["grateful", "thankful", "appreciative", "blessed"]
    ):
        emotion_scores["grateful"] = emotion_scores.get("grateful", 0.0) + max(
            emotion_score, 0.6
        )
    if any(
        word in combined
        for word in [
            "empathetic",
            "sympathetic",
            "compassionate",
            "caring",
            "supportive",
        ]
    ):
        emotion_scores["empathetic"] = emotion_scores.get("empathetic", 0.0) + max(
            emotion_score, 0.55
        )
    if any(
        word in combined
        for word in ["motivated", "driven", "energized", "inspired", "determined"]
    ):
        emotion_scores["motivated"] = emotion_scores.get("motivated", 0.0) + max(
            emotion_score, sentiment_score
        )
    if any(
        word in combined for word in ["relieved", "comforted", "reassured", "lightened"]
    ):
        emotion_scores["relieved"] = emotion_scores.get("relieved", 0.0) + max(
            emotion_score, 0.55
        )
    if any(
        word in combined
        for word in ["bored", "disengaged", "tired", "uninterested", "blah"]
    ):
        emotion_scores["bored"] = emotion_scores.get("bored", 0.0) + max(
            emotion_score, 0.5
        )
    if any(
        word in combined
        for word in ["conflicted", "mixed feelings", "ambivalent", "torn"]
    ):
        emotion_scores["conflicted"] = emotion_scores.get("conflicted", 0.0) + max(
            emotion_score, 0.45
        )

    # Lexical reinforcement from raw text
    if raw_text:
        text_lower = raw_text.lower()
        for emotion, keywords in DIALOGUE_EMOTIONS.items():
            bonus = 0.0
            for keyword in keywords:
                if keyword in text_lower:
                    bonus += LEXICON_BONUS
            if bonus > 0.0:
                emotion_scores[emotion] = emotion_scores.get(emotion, 0.0) + min(
                    bonus, LEXICON_BONUS_CAP
                )

    if not emotion_scores:
        emotion_scores["neutral"] = 0.5

    total_score = sum(emotion_scores.values()) or 1.0
    normalized = {
        emotion: score / total_score for emotion, score in emotion_scores.items()
    }
    full_vector = {
        emotion: round(normalized.get(emotion, 0.0), 6) for emotion in DIALOGUE_EMOTIONS
    }

    detected_emotions = [
        {
            "emotion": emotion,
            "score": round(normalized.get(emotion, 0.0), 6),
            "confidence": "high"
            if normalized.get(emotion, 0.0) >= 0.7
            else "medium"
            if normalized.get(emotion, 0.0) >= 0.4
            else "low",
        }
        for emotion in normalized
    ]
    detected_emotions.sort(key=lambda x: x["score"], reverse=True)

    threshold = 0.05
    filtered = [e for e in detected_emotions if e["score"] >= threshold]
    if not filtered:
        filtered = (
            detected_emotions[:1]
            if detected_emotions
            else [{"emotion": "neutral", "score": 0.5, "confidence": "low"}]
        )
    elif len(filtered) < 5 and len(detected_emotions) > len(filtered):
        filtered = detected_emotions[: min(8, len(detected_emotions))]

    return filtered, full_vector


def map_to_dialogue_emotion(sentiment_label: str, emotion_label: str) -> str:
    """Map sentiment/emotion labels to dialogue emotion categories (backward compatibility)"""
    combined = f"{sentiment_label} {emotion_label}".lower()

    for dialogue_emotion, keywords in DIALOGUE_EMOTIONS.items():
        if any(keyword in combined for keyword in keywords):
            return dialogue_emotion

    # Default mappings
    if "positive" in combined or "happy" in combined or "joy" in combined:
        return "happy"
    elif "negative" in combined or "sad" in combined or "anger" in combined:
        return "sad"
    elif "confused" in combined or "uncertain" in combined:
        return "confused"

    return "neutral"


# ---------- New Analysis Functions ----------
def detect_questions(text: str) -> List[Dict[str, Any]]:
    """Detect questions in text with improved accuracy"""
    questions = []
    text_lower = text.lower()

    # Remove duplicates by tracking positions
    found_positions = set()

    for pattern in QUESTION_PATTERNS:
        matches = re.finditer(pattern, text_lower, re.IGNORECASE)
        for match in matches:
            pos = match.start()
            if pos in found_positions:
                continue  # Skip duplicates
            found_positions.add(pos)

            # Extract context around the question
            start = max(0, pos - 50)
            end = min(len(text), pos + 100)
            context = text[start:end].strip()

            # Calculate confidence based on pattern type and context
            confidence = 0.8 if pattern == r"\?" else 0.6
            if len(context) > 20 and any(
                word in context.lower()
                for word in ["what", "how", "why", "when", "where", "who"]
            ):
                confidence += 0.1

            questions.append(
                {
                    "question_text": context,
                    "pattern_matched": pattern,
                    "position": pos,
                    "confidence": min(1.0, confidence),
                }
            )

    # Sort by position and remove low confidence
    questions = [q for q in questions if q["confidence"] >= 0.5]
    questions.sort(key=lambda x: x["position"])

    return questions


def detect_action_items(text: str) -> List[Dict[str, Any]]:
    """Detect action items in text with improved accuracy"""
    action_items = []
    text_lower = text.lower()

    # Remove duplicates by tracking positions
    found_positions = set()

    for pattern in ACTION_PATTERNS:
        matches = re.finditer(pattern, text_lower, re.IGNORECASE)
        for match in matches:
            pos = match.start()
            if pos in found_positions:
                continue  # Skip duplicates
            found_positions.add(pos)

            # Extract context around the action item
            start = max(0, pos - 100)
            end = min(len(text), pos + 150)
            context = text[start:end].strip()

            # Calculate confidence based on pattern strength and context
            confidence = 0.7
            if any(
                word in context.lower()
                for word in [
                    "assign",
                    "responsible",
                    "deadline",
                    "due",
                    "must",
                    "need to",
                ]
            ):
                confidence += 0.1
            if any(
                word in context.lower()
                for word in ["next week", "tomorrow", "by", "before"]
            ):
                confidence += 0.1

            action_items.append(
                {
                    "action_text": context,
                    "pattern_matched": pattern,
                    "position": pos,
                    "confidence": min(1.0, confidence),
                }
            )

    # Sort by position and remove low confidence
    action_items = [a for a in action_items if a["confidence"] >= 0.6]
    action_items.sort(key=lambda x: x["position"])

    return action_items


def extract_topics(text: str) -> List[str]:
    """Extract topics from text with improved scoring"""
    text_lower = text.lower()
    topic_scores = {}

    for topic, keywords in TOPIC_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword in text_lower:
                # Weight by keyword length and frequency
                weight = len(keyword) / 10  # Longer keywords get more weight
                count = text_lower.count(keyword)
                score += weight * count

        if score > 0:
            topic_scores[topic] = score

    # Return topics with score above threshold, sorted by score
    threshold = 0.3
    return [
        topic
        for topic, score in sorted(
            topic_scores.items(), key=lambda x: x[1], reverse=True
        )
        if score >= threshold
    ]


def calculate_emotion_correlations(analyses: List[Dict]) -> Dict[str, Dict[str, Any]]:
    """Calculate enhanced correlations between emotions"""
    emotion_pairs = defaultdict(list)
    emotion_sequences = []

    # Create emotion sequences
    emotions = [analysis.get("dialogue_emotion", "neutral") for analysis in analyses]
    emotion_sequences = emotions

    # Find emotion pairs (consecutive emotions)
    for i in range(len(emotions) - 1):
        current_emotion = emotions[i]
        next_emotion = emotions[i + 1]
        emotion_pairs[current_emotion].append(next_emotion)

    # Calculate transition probabilities and statistics
    correlations = {}
    for emotion, following_emotions in emotion_pairs.items():
        if following_emotions:
            emotion_counts = Counter(following_emotions)
            total = len(following_emotions)
            top_label, top_count, top_prob = None, 0, 0.0
            if total > 0 and emotion_counts:
                top_label, top_count = emotion_counts.most_common(1)[0]
                top_prob = top_count / total

            correlations[emotion] = {
                "transitions": {
                    following: count / total
                    for following, count in emotion_counts.items()
                },
                "total_transitions": total,
                "most_common_next": {
                    "emotion": top_label,
                    "count": top_count,
                    "probability": top_prob,
                }
                if top_label is not None
                else None,
                "transition_diversity": len(emotion_counts)
                / len(DIALOGUE_EMOTIONS),  # How diverse are the transitions
            }

    # Add overall emotion statistics
    overall_stats = {
        "emotion_frequency": dict(Counter(emotions)),
        "emotion_changes": sum(
            1 for i in range(len(emotions) - 1) if emotions[i] != emotions[i + 1]
        ),
        "total_emotions": len(emotions),
        "stability_score": 1
        - (
            sum(1 for i in range(len(emotions) - 1) if emotions[i] != emotions[i + 1])
            / max(1, len(emotions) - 1)
        ),
    }

    return {"emotion_transitions": correlations, "overall_stats": overall_stats}


def analyze_topic_sentiment(analyses: List[Dict]) -> Dict[str, Dict[str, Any]]:
    """Analyze sentiment per topic with enhanced statistics"""
    topic_sentiments = defaultdict(
        lambda: {
            "emotions": Counter(),
            "segments": [],
            "total_segments": 0,
            "time_spans": [],
            "confidence_scores": [],
        }
    )

    for analysis in analyses:
        text = analysis.get("text", "")
        emotion = analysis.get("dialogue_emotion", "neutral")
        topics = extract_topics(text)
        start_time = analysis.get("start_time", 0)
        confidence = max(
            analysis.get("sentiment", {}).get("score", 0),
            analysis.get("emotion", {}).get("score", 0),
        )

        for topic in topics:
            topic_sentiments[topic]["emotions"][emotion] += 1
            topic_sentiments[topic]["segments"].append(
                {
                    "text": text[:100] + "..." if len(text) > 100 else text,
                    "emotion": emotion,
                    "time": start_time,
                    "confidence": confidence,
                }
            )
            topic_sentiments[topic]["total_segments"] += 1
            topic_sentiments[topic]["time_spans"].append(start_time)
            topic_sentiments[topic]["confidence_scores"].append(confidence)

    # Calculate enhanced statistics
    result = {}
    for topic, data in topic_sentiments.items():
        total = data["total_segments"]
        if total > 0:
            emotion_percentages = {
                emotion: (count / total) * 100
                for emotion, count in data["emotions"].items()
            }
            dominant_emotion = (
                data["emotions"].most_common(1)[0][0] if data["emotions"] else "neutral"
            )

            # Calculate time span and average confidence
            time_spans = data["time_spans"]
            time_span = max(time_spans) - min(time_spans) if len(time_spans) > 1 else 0
            avg_confidence = (
                sum(data["confidence_scores"]) / len(data["confidence_scores"])
                if data["confidence_scores"]
                else 0
            )

            result[topic] = {
                "total_segments": total,
                "emotion_counts": dict(data["emotions"]),
                "emotion_percentages": emotion_percentages,
                "dominant_emotion": dominant_emotion,
                "sample_segments": data["segments"][:5],  # Top 5 examples
                "time_span_seconds": time_span,
                "average_confidence": round(avg_confidence, 3),
                "emotion_diversity": len(data["emotions"]) / len(DIALOGUE_EMOTIONS),
            }

    return result


# ---------- Main Analysis ----------
def analyze_sentiment_batch(
    texts: List[str], sentiment_pipe, emotion_pipe=None, zero_shot_pipe=None
) -> List[Dict[str, Any]]:
    """Analyze multiple texts in batch for better performance"""
    results = []
    zero_shot_results = None
    zero_shot_labels = list(DIALOGUE_EMOTIONS.keys())

    # Batch sentiment analysis
    try:
        sentiment_batch_results = (
            sentiment_pipe(texts) if len(texts) > 1 else [sentiment_pipe(texts[0])]
        )
    except Exception as e:
        print(f"[sentiment] Batch error, falling back to individual: {e}")
        sentiment_batch_results = [sentiment_pipe(text) for text in texts]

    # Batch emotion analysis
    emotion_batch_results = None
    if emotion_pipe:
        try:
            emotion_batch_results = (
                emotion_pipe(texts) if len(texts) > 1 else [emotion_pipe(texts[0])]
            )
        except Exception as e:
            print(f"[emotion] Batch error, falling back to individual: {e}")
            emotion_batch_results = (
                [emotion_pipe(text) for text in texts] if emotion_pipe else None
            )

    # Zero-shot reinforcement
    if zero_shot_pipe:
        try:
            raw_zero_shot = zero_shot_pipe(
                texts if len(texts) > 1 else texts[0],
                candidate_labels=zero_shot_labels,
                multi_label=True,
            )
            if isinstance(raw_zero_shot, dict):
                zero_shot_results = [raw_zero_shot]
            else:
                zero_shot_results = list(raw_zero_shot)
        except Exception as e:
            print(f"[zero-shot] Error during batch classification: {e}")
            zero_shot_results = None

    # Process results
    for i, text in enumerate(texts):
        sentiment_result = (
            sentiment_batch_results[i] if i < len(sentiment_batch_results) else None
        )
        emotion_result = (
            emotion_batch_results[i]
            if emotion_batch_results and i < len(emotion_batch_results)
            else None
        )
        zero_shot_result = (
            zero_shot_results[i]
            if zero_shot_results and i < len(zero_shot_results)
            else None
        )

        result = {
            "text": text,
            "sentiment": {},
            "emotion": {},
            "dialogue_emotions": [],
            "primary_emotion": "neutral",
            "zero_shot": zero_shot_result,
        }

        # Process sentiment
        if sentiment_result:
            try:
                all_sentiments = normalize_pipeline_scores(sentiment_result)
                all_sentiments.sort(key=lambda x: x["score"], reverse=True)
                best_sentiment = all_sentiments[0] if all_sentiments else None
                result["sentiment"] = {
                    "label": best_sentiment["label"] if best_sentiment else "neutral",
                    "score": best_sentiment["score"] if best_sentiment else 0.5,
                    "all_scores": all_sentiments,
                    "top_3": all_sentiments[:3],
                }
            except Exception:
                result["sentiment"] = {
                    "label": "neutral",
                    "score": 0.5,
                    "all_scores": [],
                    "top_3": [],
                }
        else:
            result["sentiment"] = {
                "label": "neutral",
                "score": 0.5,
                "all_scores": [],
                "top_3": [],
            }

        # Process emotion
        if emotion_result:
            try:
                all_emotions = normalize_pipeline_scores(emotion_result)
                all_emotions.sort(key=lambda x: x["score"], reverse=True)
                best_emotion = all_emotions[0] if all_emotions else None
                threshold = 0.05
                top_emotions = [e for e in all_emotions if e["score"] >= threshold][:8]
                result["emotion"] = {
                    "label": best_emotion["label"] if best_emotion else "",
                    "score": best_emotion["score"] if best_emotion else 0,
                    "all_scores": all_emotions,
                    "top_emotions": top_emotions,
                }
            except Exception:
                result["emotion"] = {
                    "label": "",
                    "score": 0,
                    "all_scores": [],
                    "top_emotions": [],
                }
        else:
            result["emotion"] = {
                "label": "",
                "score": 0,
                "all_scores": [],
                "top_emotions": [],
            }

        # Map to dialogue emotions with zero-shot and lexical reinforcement
        dialogue_emotions, emotion_vector = map_to_multiple_dialogue_emotions(
            result["sentiment"], result["emotion"], None, text
        )
        result["dialogue_emotions"] = dialogue_emotions
        result["primary_emotion"] = (
            dialogue_emotions[0].get("emotion", "neutral")
            if dialogue_emotions
            else "neutral"
        )
        result["dialogue_emotion"] = result["primary_emotion"]
        result["emotion_vector"] = emotion_vector

        results.append(result)

    return results


def analyze_transcript_segments(
    segments: List[Dict], sentiment_pipe, emotion_pipe=None, zero_shot_pipe=None
) -> List[Dict]:
    """Analyze all segments of a transcript with enhanced features - optimized with batch processing"""
    results = []

    # Prepare segments for batch processing
    valid_segments = []
    segment_metadata = []

    for i, segment in enumerate(segments):
        text = segment.get("text", "").strip()
        if not text:
            continue

        valid_segments.append(text)
        segment_metadata.append(
            {
                "index": i,
                "start_time": segment.get("start", 0.0),
                "end_time": segment.get("end", 0.0),
                "text": text,
            }
        )

    if not valid_segments:
        return results

    # Batch size: larger for GPU, smaller for CPU
    batch_size = 32 if torch.cuda.is_available() else 16
    total_batches = (len(valid_segments) + batch_size - 1) // batch_size

    print(
        f"[batch] Processing {len(valid_segments)} segments in {total_batches} batches (batch_size={batch_size})"
    )

    # Process in batches
    for batch_idx in range(0, len(valid_segments), batch_size):
        batch_texts = valid_segments[batch_idx : batch_idx + batch_size]
        batch_metadata = segment_metadata[batch_idx : batch_idx + batch_size]
        current_batch = (batch_idx // batch_size) + 1

        print(
            f"[batch {current_batch}/{total_batches}] Processing {len(batch_texts)} segments..."
        )

        # Batch sentiment/emotion analysis
        batch_analyses = analyze_sentiment_batch(
            batch_texts, sentiment_pipe, emotion_pipe, zero_shot_pipe
        )

        # Add enhanced features to each analysis
        for analysis, meta in zip(batch_analyses, batch_metadata):
            analysis.update(
                {
                    "segment_index": meta["index"],
                    "start_time": meta["start_time"],
                    "end_time": meta["end_time"],
                    "duration": meta["end_time"] - meta["start_time"],
                    "questions": detect_questions(meta["text"]),
                    "action_items": detect_action_items(meta["text"]),
                    "topics": extract_topics(meta["text"]),
                }
            )

            # Print progress for first item in batch
            if batch_idx == 0 or (batch_idx // batch_size) % 10 == 0:
                print(
                    f"[{meta['index']+1:3d}] [{hms(meta['start_time'])}] {meta['text'][:80]}..."
                )

            results.append(analysis)

        # Monitor memory every 10 batches
        if current_batch % 10 == 0:
            monitor_memory()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    print(f"[batch] Completed processing {len(results)} segments")
    return results


def generate_emotion_summary(analyses: List[Dict]) -> Dict[str, Any]:
    """Generate comprehensive summary with enhanced features - supports multiple emotions"""
    emotion_weights: Dict[str, float] = defaultdict(float)
    primary_counts: Dict[str, int] = defaultdict(int)
    emotion_timeline = []
    all_questions = []
    all_action_items = []
    multi_emotion_segments = []  # Segments with multiple emotions

    for analysis in analyses:
        # Get primary emotion (for backward compatibility)
        primary_emotion = analysis.get(
            "primary_emotion", analysis.get("dialogue_emotion", "neutral")
        )
        primary_counts[primary_emotion] += 1

        # Get all detected emotions
        dialogue_emotions = analysis.get("dialogue_emotions", [])
        emotion_vector = analysis.get("emotion_vector", {})
        if not dialogue_emotions:
            # Fallback to single emotion
            dialogue_emotions = [
                {"emotion": primary_emotion, "score": 0.5, "confidence": "medium"}
            ]
        if not emotion_vector:
            total_score = (
                sum(max(float(emo.get("score", 0.0)), 0.0) for emo in dialogue_emotions)
                or 1.0
            )
            emotion_vector = {}
            for emo in dialogue_emotions:
                emo_name = emo.get("emotion", primary_emotion)
                score = max(float(emo.get("score", 0.0)), 0.0) / total_score
                emotion_vector[emo_name] = emotion_vector.get(emo_name, 0.0) + score
        analysis["emotion_vector"] = emotion_vector

        # Normalise scores so each segment contributes weight 1.0 in total
        for emo_name, weight in emotion_vector.items():
            emotion_weights[emo_name] += weight

        # Track segments with multiple emotions
        if len(dialogue_emotions) > 1:
            multi_emotion_segments.append(
                {
                    "time": analysis.get("start_time", 0),
                    "emotions": dialogue_emotions,
                    "text": analysis.get("text", "")[:100],
                }
            )

        emotion_timeline.append(
            {
                "time": analysis.get("start_time", 0),
                "emotion": primary_emotion,
                "emotions": dialogue_emotions,  # Include all emotions
                "text": analysis.get("text", "")[:100],
                "confidence": max(
                    analysis.get("sentiment", {}).get("score", 0),
                    analysis.get("emotion", {}).get("score", 0),
                ),
                "vector": emotion_vector,
            }
        )

        # Collect questions and action items
        all_questions.extend(analysis.get("questions", []))
        all_action_items.extend(analysis.get("action_items", []))

    total_segments = len(analyses)
    total_weight = sum(emotion_weights.values()) or 1.0
    emotion_counts = {
        emotion: round(weight, 3) for emotion, weight in emotion_weights.items()
    }
    primary_emotion_counts = dict(primary_counts)
    emotion_percentages = {
        emotion: (weight / total_weight * 100)
        for emotion, weight in emotion_weights.items()
    }
    dominant_emotion = (
        max(emotion_weights.items(), key=lambda item: item[1])[0]
        if emotion_weights
        else "neutral"
    )

    # Enhanced summary with new features
    summary = {
        "total_segments": total_segments,
        "emotion_counts": emotion_counts,
        "primary_emotion_counts": primary_emotion_counts,
        "emotion_percentages": emotion_percentages,
        "dominant_emotion": dominant_emotion,
        "timeline": sorted(emotion_timeline, key=lambda x: x["time"]),
        # Multi-emotion features
        "multi_emotion_segments": {
            "total": len(multi_emotion_segments),
            "percentage": (len(multi_emotion_segments) / total_segments * 100)
            if total_segments > 0
            else 0,
            "examples": multi_emotion_segments[:10],  # Top 10 examples
        },
        # New features
        "topic_sentiment": analyze_topic_sentiment(analyses),
        "emotion_correlations": calculate_emotion_correlations(analyses),
        "questions_detected": {
            "total_questions": len(all_questions),
            "questions_by_time": sorted(
                all_questions, key=lambda x: x.get("position", 0)
            ),
            "question_examples": all_questions[:10],  # Top 10 examples
        },
        "action_items_detected": {
            "total_actions": len(all_action_items),
            "actions_by_time": sorted(
                all_action_items, key=lambda x: x.get("position", 0)
            ),
            "action_examples": all_action_items[:10],  # Top 10 examples
        },
    }

    return summary


# ---------- Output Functions ----------
def write_sentiment_json(
    base: str, analyses: List[Dict], summary: Dict[str, Any], model_used: str
):
    """Write sentiment analysis to JSON"""
    SENTIMENT_DIR.mkdir(exist_ok=True)

    output = {
        "source": f"{base}",
        "model_used": model_used,
        "analyzed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": summary,
        "detailed_analyses": analyses,
    }

    json_path = SENTIMENT_DIR / f"{base}.sentiment.json"
    json_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return json_path


# ---------- Main Function ----------
def main():
    parser = argparse.ArgumentParser(
        description="Analyze dialogue sentiment in transcripts"
    )
    parser.add_argument("--file", help="Specific transcript file to analyze")
    parser.add_argument(
        "--lang",
        choices=["en", "nl", "auto"],
        default="auto",
        help="Language for analysis",
    )
    parser.add_argument(
        "--emotion",
        action="store_true",
        help="Enable emotion detection (slower but more detailed)",
    )
    parser.add_argument(
        "--cpu-only", action="store_true", help="Force CPU usage (skip GPU)"
    )
    args = parser.parse_args()

    # Check system status
    check_gpu_status()

    print("[start] Finding transcripts...")

    if args.file:
        transcript_files = [Path(args.file)]
        if not transcript_files[0].exists():
            print(f"[error] File not found: {args.file}")
            return
    else:
        transcript_files = find_transcripts()

    print(f"[found] {len(transcript_files)} transcript file(s)")

    # Load first transcript for language detection
    first_transcript = load_transcript(transcript_files[0])
    sample_text = " ".join(s.get("text", "") for s in first_transcript["segments"][:5])

    if args.lang == "auto":
        detected_lang = detect_lang_from_text(sample_text)
    else:
        detected_lang = args.lang

    print(f"[language] detected: {detected_lang}")

    # Setup analysis pipelines
    sentiment_pipe, sentiment_model = setup_sentiment_pipeline(
        detected_lang, force_cpu=args.cpu_only
    )
    emotion_pipe, emotion_model = None, None
    zero_shot_pipe, zero_shot_model = None, ""

    if args.emotion:
        emotion_pipe, emotion_model = setup_emotion_pipeline(force_cpu=args.cpu_only)
        zero_shot_pipe, zero_shot_model = setup_zero_shot_pipeline(
            force_cpu=args.cpu_only
        )

    print(f"[models] sentiment: {sentiment_model}")
    if emotion_model:
        print(f"[models] emotion: {emotion_model}")
    if zero_shot_model:
        print(f"[models] zero-shot: {zero_shot_model}")

    # Analyze each transcript
    for transcript_file in transcript_files:
        print(f"\n[analyzing] {transcript_file.name}")

        try:
            transcript_data = load_transcript(transcript_file)
            segments = transcript_data["segments"]
            base_name = transcript_data["base"]

            print(f"[info] {len(segments)} segments to analyze")

            # Analyze segments
            analyses = analyze_transcript_segments(
                segments, sentiment_pipe, emotion_pipe, zero_shot_pipe
            )

            # Generate summary
            summary = generate_emotion_summary(analyses)

            # Write outputs
            json_path = write_sentiment_json(
                base_name, analyses, summary, sentiment_model
            )

            print(f"[done] JSON: {json_path}")

            # Print enhanced summary
            print(f"[summary] Dominant emotion: {summary['dominant_emotion']}")
            print(f"[summary] Emotion distribution:")
            for emotion, percentage in sorted(
                summary["emotion_percentages"].items(), key=lambda x: x[1], reverse=True
            ):
                print(f"         {emotion}: {percentage:.1f}%")

            # Multi-emotion summary
            multi_emotion = summary.get("multi_emotion_segments", {})
            if multi_emotion.get("total", 0) > 0:
                print(
                    f"[summary] Segments with multiple emotions: {multi_emotion['total']} ({multi_emotion.get('percentage', 0):.1f}%)"
                )

            # New features summary
            questions_count = summary.get("questions_detected", {}).get(
                "total_questions", 0
            )
            actions_count = summary.get("action_items_detected", {}).get(
                "total_actions", 0
            )
            print(f"[summary] Questions detected: {questions_count}")
            print(f"[summary] Action items detected: {actions_count}")

            # Topic sentiment summary
            topic_sentiment = summary.get("topic_sentiment", {})
            if topic_sentiment:
                print(f"[summary] Topics analyzed: {len(topic_sentiment)}")
                for topic, data in topic_sentiment.items():
                    print(
                        f"         {topic}: {data['dominant_emotion']} ({data['total_segments']} segments)"
                    )

            # Emotion correlations summary
            correlations = summary.get("emotion_correlations", {})
            if correlations:
                overall_stats = correlations.get("overall_stats", {})
                transitions = correlations.get("emotion_transitions", {})

                if overall_stats:
                    stability = overall_stats.get("stability_score", 0)
                    changes = overall_stats.get("emotion_changes", 0)
                    print(
                        f"[summary] Emotion stability: {stability:.2f} (changes: {changes})"
                    )

                if transitions:
                    print(f"[summary] Emotion transitions:")
                    for emotion, data in transitions.items():
                        next_info = data.get("most_common_next") or {}
                        next_emotion = next_info.get("emotion")
                        probability = next_info.get("probability", 0.0)
                        count = next_info.get("count", 0)
                        if next_emotion:
                            print(
                                f"         {emotion} → {next_emotion} ({probability*100:.1f}% of {count} transitions)"
                            )

        except Exception as e:
            print(f"[error] Failed to analyze {transcript_file}: {e}")
            continue


if __name__ == "__main__":
    main()
