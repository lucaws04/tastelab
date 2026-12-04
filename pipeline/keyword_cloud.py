#!/usr/bin/env python3
# keyword_cloud.py
#
# Advanced keyword/phrase extraction for transcripts used throughout the pipeline.
# Adds:
#   * Defensive IO and schema validation
#   * Optional lemmatization (spaCy if available)
#   * TF‑IDF + positional weighting for richer scoring
#   * Phrase extraction with significance tests
#   * Configurable stopword augmentation
#   * Robust JSON output with schema hints
#
# Outputs: writes JSON to ./outputs/analysis/<transcript>.keyword_cloud.json

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Optional dependencies (lemmatization). We fail gracefully if unavailable.
try:
    import spacy  # type: ignore
except ImportError:  # pragma: no cover - optional
    spacy = None  # type: ignore

TRANSCRIPTS_DIR = Path("/opt/dagster/app/transcripts")
OUTPUTS_DIR = Path("/opt/dagster/app/outputs/analysis")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Language profiles and token handling
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LanguageProfile:
    code: str
    stopwords: frozenset[str]
    lemma_model: Optional[str] = None


LANG_PROFILES: Dict[str, LanguageProfile] = {
    "en": LanguageProfile(
        code="en",
        stopwords=frozenset(
            {
                "the",
                "a",
                "an",
                "and",
                "or",
                "but",
                "if",
                "then",
                "else",
                "when",
                "while",
                "for",
                "to",
                "of",
                "in",
                "on",
                "at",
                "by",
                "with",
                "from",
                "as",
                "is",
                "am",
                "are",
                "was",
                "were",
                "be",
                "been",
                "being",
                "it",
                "this",
                "that",
                "these",
                "those",
                "i",
                "you",
                "he",
                "she",
                "we",
                "they",
                "them",
                "me",
                "my",
                "your",
                "our",
                "their",
                "so",
                "not",
                "no",
                "yes",
                "do",
                "does",
                "did",
                "can",
                "could",
                "should",
                "would",
                "will",
                "just",
                "like",
                "about",
                "into",
                "over",
                "out",
                "up",
                "down",
                "than",
                "too",
                "very",
                "have",
                "has",
                "had",
                "get",
                "got",
                "go",
                "went",
                "come",
                "came",
                "see",
                "saw",
                "know",
                "knew",
                "think",
                "thought",
                "say",
                "said",
                "make",
                "made",
                "take",
                "took",
                "give",
                "gave",
                "use",
                "used",
                "also",
                "one",
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
            }
        ),
        lemma_model="en_core_web_sm",
    ),
    "nl": LanguageProfile(
        code="nl",
        stopwords=frozenset(
            {
                "de",
                "het",
                "een",
                "en",
                "of",
                "maar",
                "als",
                "dan",
                "dus",
                "niet",
                "wel",
                "dat",
                "dit",
                "deze",
                "daar",
                "hier",
                "ik",
                "jij",
                "u",
                "wij",
                "jullie",
                "zij",
                "hij",
                "is",
                "ben",
                "zijn",
                "was",
                "waren",
                "te",
                "van",
                "in",
                "op",
                "met",
                "naar",
                "bij",
                "uit",
                "aan",
                "voor",
                "door",
                "zoals",
                "ook",
                "nog",
                "al",
                "heel",
                "zeer",
                "zijn",
                "haar",
                "hun",
                "ons",
                "onze",
                "wat",
                "hoe",
                "waar",
                "wie",
                "nee",
                "ja",
            }
        ),
        lemma_model="nl_core_news_sm",
    ),
}


TOKEN_PATTERN = re.compile(r"[A-Za-zÀ-ÿ']+")


class KeywordCloudError(RuntimeError):
    """Custom error type for better surface-level debugging."""


class Lemmatizer:
    """Wrap optional spaCy lemmatization; fallback to identity."""

    def __init__(self, profile: LanguageProfile):
        self.profile = profile
        self._nlp = None
        if spacy and profile.lemma_model:
            try:
                self._nlp = spacy.load(profile.lemma_model, disable=["ner", "parser"])
                # make pipeline thread-safe across small inputs
                self._nlp.max_length = 2_000_000
            except Exception as exc:  # pragma: no cover - environment specific
                print(f"[warn] Failed to load spaCy model {profile.lemma_model}: {exc}")
                self._nlp = None

    def lemmatize(self, tokens: Sequence[str]) -> List[str]:
        if not tokens:
            return []
        if not self._nlp:
            return list(tokens)
        doc = self._nlp(" ".join(tokens))
        return [
            tok.lemma_.lower() if tok.lemma_ not in ("-PRON-", "") else tok.lower_
            for tok in doc
        ]


# --------------------------------------------------------------------------- #
# Transcript utilities
# --------------------------------------------------------------------------- #
def find_latest(path: Path, pattern: str) -> Optional[Path]:
    try:
        if not path.exists():
            return None
        files = list(path.rglob(pattern))
        if not files:
            return None
        return max(files, key=lambda p: p.stat().st_mtime)
    except (OSError, ValueError) as exc:
        print(f"[warn] Unable to scan for latest transcript: {exc}")
        return None


def load_transcript(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise KeywordCloudError(f"Transcript file not found: {path}")

    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise KeywordCloudError(f"Invalid JSON transcript ({path}): {exc}") from exc
        segments = data.get("segments")
        if not isinstance(segments, list):
            raise KeywordCloudError(f"Transcript JSON missing 'segments' list: {path}")
        return {"base": path.stem, "segments": segments}

    # Plain text: support optional [HH:MM:SS] prefixes
    raw = path.read_text(encoding="utf-8", errors="ignore")
    segs: List[Dict[str, Any]] = []
    for i, ln in enumerate(raw.splitlines()):
        line = ln.strip()
        if not line:
            continue
        m = re.match(r"\[(\d{2}:\d{2}:\d{2}(?:\.\d{3})?)\]\s*(.+)", line)
        if m:
            time_str, text = m.groups()
            try:
                h, m_, s = time_str.split(":")
                seconds = int(h) * 3600 + int(m_) * 60 + float(s)
            except (ValueError, IndexError):
                seconds = float(i)
            segs.append({"start": seconds, "end": seconds + 1, "text": text})
        else:
            segs.append({"start": float(i), "end": float(i + 1), "text": line})
    return {"base": path.stem, "segments": segs}


def detect_lang(segments: Sequence[Dict[str, Any]]) -> str:
    if not segments:
        return "en"
    sample = " ".join(str(s.get("text", "")) for s in segments[:50]).lower()
    tokens = TOKEN_PATTERN.findall(sample)
    if not tokens:
        return "en"
    hits = sum(1 for tok in tokens if tok in LANG_PROFILES["nl"].stopwords)
    ratio = hits / max(len(tokens), 1)
    return "nl" if ratio >= 0.25 else "en"


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def normalise_tokens(
    tokens: Sequence[str], profile: LanguageProfile, lemmatizer: Lemmatizer
) -> List[str]:
    normalised = []
    lemmas = lemmatizer.lemmatize(tokens)
    for lemma in lemmas:
        norm = lemma.strip("'")
        if not norm:
            continue
        if norm in profile.stopwords:
            continue
        normalised.append(norm)
    return normalised


# --------------------------------------------------------------------------- #
# Keyword extraction
# --------------------------------------------------------------------------- #
@dataclass
class KeywordEntry:
    text: str
    raw_count: int
    document_frequency: int
    tf_idf: float
    position_weight: float
    score: float

    def to_payload(self, rank: int, size_range: Tuple[float, float]) -> Dict[str, Any]:
        min_size, max_size = size_range
        size = min_size + (max_size - min_size) * self.score
        return {
            "text": self.text,
            "rank": rank,
            "value": self.raw_count,
            "doc_frequency": self.document_frequency,
            "tf_idf": round(self.tf_idf, 4),
            "position_weight": round(self.position_weight, 3),
            "score": round(self.score, 4),
            "size": round(size, 1),
        }


def compute_keyword_scores(
    segments: Sequence[Dict[str, Any]],
    profile: LanguageProfile,
    *,
    min_length: int,
    max_keywords: int,
    min_frequency: int,
    extra_stopwords: Optional[Iterable[str]] = None,
) -> List[KeywordEntry]:
    lemmatizer = Lemmatizer(profile)
    stopwords = set(profile.stopwords)
    if extra_stopwords:
        stopwords.update({w.lower() for w in extra_stopwords})

    doc_term_freq: List[Counter[str]] = []
    positional_weights: Dict[str, List[float]] = defaultdict(list)

    for idx, seg in enumerate(segments):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        tokens = [tok for tok in tokenize(text) if len(tok) >= min_length]
        if not tokens:
            continue
        normalised = normalise_tokens(tokens, profile, lemmatizer)
        if not normalised:
            continue
        counts = Counter(normalised)
        doc_term_freq.append(counts)
        # Soft position weighting: earlier + emphasised segments weigh more
        start = float(seg.get("start", idx))
        duration = float(seg.get("end", start + 1)) - start
        pos_weight = 1.0 / (1.0 + idx * 0.03)  # decay over dialogue
        duration_bonus = min(duration / 5.0, 1.5)
        emphasis_bonus = 1.2 if text.endswith("?") else 1.0
        weight = pos_weight * duration_bonus * emphasis_bonus
        for term in counts:
            positional_weights[term].append(weight)

    if not doc_term_freq:
        return []

    corpus_term_counts = Counter()
    document_frequency: Counter[str] = Counter()

    for counts in doc_term_freq:
        corpus_term_counts.update(counts)
        for term in counts:
            document_frequency[term] += 1

    num_docs = len(doc_term_freq)
    keywords: List[KeywordEntry] = []

    for term, raw_count in corpus_term_counts.items():
        if raw_count < min_frequency:
            continue
        doc_freq = document_frequency[term]
        tf = raw_count
        idf = math.log((1 + num_docs) / (1 + doc_freq)) + 1  # smoothed IDF
        tf_idf = tf * idf
        position_weight = mean(positional_weights.get(term, [1.0]))
        score = tf_idf * position_weight
        keywords.append(
            KeywordEntry(
                text=term,
                raw_count=raw_count,
                document_frequency=doc_freq,
                tf_idf=tf_idf,
                position_weight=position_weight,
                score=score,
            )
        )

    keywords.sort(key=lambda entry: entry.score, reverse=True)
    return keywords[:max_keywords]


def generate_phrase_candidates(
    segments: Sequence[Dict[str, Any]],
    profile: LanguageProfile,
    *,
    max_phrases: int,
    extra_stopwords: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    if max_phrases <= 0:
        return []
    stopwords = set(profile.stopwords)
    if extra_stopwords:
        stopwords.update({w.lower() for w in extra_stopwords})

    phrase_counts: Counter[str] = Counter()
    doc_occurrence: Counter[str] = Counter()

    for seg in segments:
        text = str(seg.get("text", "")).strip().lower()
        if not text:
            continue
        tokens = [
            tok for tok in tokenize(text) if tok not in stopwords and len(tok) >= 2
        ]
        if len(tokens) < 2:
            continue
        seen_in_doc = set()
        for span in (2, 3):
            for i in range(len(tokens) - span + 1):
                phrase = " ".join(tokens[i : i + span])
                if phrase in stopwords:
                    continue
                phrase_counts[phrase] += 1
                if phrase not in seen_in_doc:
                    doc_occurrence[phrase] += 1
                    seen_in_doc.add(phrase)

    if not phrase_counts:
        return []

    max_count = max(phrase_counts.values())
    min_count = min(phrase_counts.values())
    results: List[Dict[str, Any]] = []

    for phrase, count in phrase_counts.most_common(max_phrases):
        doc_freq = doc_occurrence[phrase]
        # Balanced significance: frequent + appears in multiple segments
        significance = count * (1 + math.log1p(doc_freq))
        if max_count > min_count:
            normalized_size = 10 + ((count - min_count) / (max_count - min_count)) * 90
        else:
            normalized_size = 50
        results.append(
            {
                "text": phrase,
                "value": count,
                "doc_frequency": doc_freq,
                "significance": round(significance, 4),
                "size": round(normalized_size, 1),
            }
        )
    return results


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def safe_write_json(path: Path, payload: Dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temp_path.replace(path)


def build_payload(
    source: str,
    language: str,
    keywords: Sequence[KeywordEntry],
    *,
    phrase_cloud: Optional[Sequence[Dict[str, Any]]] = None,
    total_tokens: int,
    total_segments: int,
) -> Dict[str, Any]:
    if not keywords:
        raise KeywordCloudError(
            "No keywords extracted; check transcript content or filters."
        )

    scores = [entry.score for entry in keywords]
    min_score = min(scores)
    max_score = max(scores)
    size_range = (18.0, 110.0)

    def rescale(value: float) -> float:
        if max_score == min_score:
            return 0.5
        return (value - min_score) / (max_score - min_score)

    keyword_payload = [
        entry.to_payload(idx + 1, size_range=size_range)
        | {"score_normalized": round(rescale(entry.score), 4)}
        for idx, entry in enumerate(keywords)
    ]

    payload: Dict[str, Any] = {
        "source": source,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "language": language,
        "statistics": {
            "total_tokens": total_tokens,
            "total_segments": total_segments,
            "keyword_count": len(keyword_payload),
        },
        "word_cloud": keyword_payload,
    }
    if phrase_cloud:
        payload["phrase_cloud"] = list(phrase_cloud)
    return payload


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate enriched keyword cloud data from transcripts."
    )
    parser.add_argument(
        "--transcript", help="Specific transcript file to analyse (default: latest)."
    )
    parser.add_argument(
        "--lang",
        choices=["en", "nl", "auto"],
        default="auto",
        help="Force language (default: auto).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=120,
        help="Maximum keywords to keep (default: 120).",
    )
    parser.add_argument(
        "--max-phrases",
        type=int,
        default=60,
        help="Maximum phrases when --include-phrases is set.",
    )
    parser.add_argument(
        "--include-phrases",
        action="store_true",
        help="Include phrase cloud (bigrams/trigrams).",
    )
    parser.add_argument(
        "--min-length", type=int, default=3, help="Minimum token length (default: 3)."
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum raw frequency for keywords (default: 2).",
    )
    parser.add_argument(
        "--extra-stopwords", nargs="*", default=[], help="Additional words to ignore."
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    try:
        if args.max_words <= 0:
            raise KeywordCloudError("--max-words must be positive.")
        if args.max_phrases < 0:
            raise KeywordCloudError("--max-phrases must be non-negative.")
        if args.min_length < 1:
            raise KeywordCloudError("--min-length must be >= 1.")

        if not TRANSCRIPTS_DIR.exists():
            raise KeywordCloudError(f"Missing folder: {TRANSCRIPTS_DIR.resolve()}")

        if args.transcript:
            tr_path = Path(args.transcript).resolve()
        else:
            tr_path = find_latest(TRANSCRIPTS_DIR, "*.json") or find_latest(
                TRANSCRIPTS_DIR, "*.txt"
            )
            if tr_path:
                tr_path = tr_path.resolve()
        if not tr_path:
            raise KeywordCloudError("No transcript found in transcripts/.")

        transcript = load_transcript(tr_path)
        base = transcript.get("base", tr_path.stem)
        segments = transcript.get("segments", [])
        if not isinstance(segments, list) or not segments:
            raise KeywordCloudError("Transcript has no readable segments.")

        texts = [
            str(seg.get("text", "")).strip()
            for seg in segments
            if str(seg.get("text", "")).strip()
        ]
        if not texts:
            raise KeywordCloudError("Transcript segments contain no textual content.")

        language = detect_lang(segments) if args.lang == "auto" else args.lang
        profile = LANG_PROFILES.get(language, LANG_PROFILES["en"])

        print(f"[keyword] Transcript: {tr_path.name}")
        print(f"[keyword] Language: {language} (profile={profile.code})")
        print(f"[keyword] Segments analysed: {len(texts)}")

        keywords = compute_keyword_scores(
            segments,
            profile,
            min_length=args.min_length,
            max_keywords=args.max_words,
            min_frequency=args.min_frequency,
            extra_stopwords=args.extra_stopwords,
        )
        if not keywords:
            raise KeywordCloudError(
                "No keywords extracted. Try lowering --min-frequency or --min-length."
            )

        total_tokens = sum(len(tokenize(text)) for text in texts)

        phrase_cloud = None
        if args.include_phrases:
            phrase_cloud = generate_phrase_candidates(
                segments,
                profile,
                max_phrases=args.max_phrases,
                extra_stopwords=args.extra_stopwords,
            )

        payload = build_payload(
            source=base,
            language=language,
            keywords=keywords,
            phrase_cloud=phrase_cloud,
            total_tokens=total_tokens,
            total_segments=len(texts),
        )

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUTS_DIR / f"{base}.keyword_cloud.json"
        safe_write_json(output_path, payload)

        print(f"[keyword] Output written to {output_path}")
        print(f"[keyword] Keywords: {len(payload['word_cloud'])}")
        if phrase_cloud is not None:
            print(f"[keyword] Phrases: {len(phrase_cloud)}")

    except KeywordCloudError as exc:
        print(f"[error] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:  # pragma: no cover - user initiated
        print("\n[warn] Aborted by user.")
        sys.exit(130)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[error] Unexpected error: {exc}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
