#!/usr/bin/env python3
"""
compare_transcripts.py
----------------------

Robust comparison between two transcripts, producing concise metrics plus JSON/Markdown
reports. Improvements over the previous implementation:

* Defensive transcript loading with schema validation.
* Token normalisation with optional spaCy lemmatisation (if installed).
* Similarity metrics: Jaccard, cosine (TF‑IDF), and difflib ratios.
* Top n-gram deltas and overlapping segments.
* Less chatty CLI output with structured logs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import spacy  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    spacy = None  # type: ignore

TRANSCRIPTS_DIR = Path("/opt/dagster/app/transcripts")
OUTPUTS_DIR = Path("/opt/dagster/app/outputs/analysis")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_PATTERN = re.compile(r"[A-Za-zÀ-ÿ']+")

STOPWORDS = {
    "en": frozenset(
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
            "also",
            "one",
            "two",
            "three",
            "four",
            "five",
        }
    ),
    "nl": frozenset(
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
            "nee",
            "ja",
            "weer",
            "eens",
            "ook",
            "nog",
            "eens",
            "tegen",
            "over",
        }
    ),
}


@dataclass
class Transcript:
    base: str
    segments: List[Dict[str, Any]]

    @property
    def text(self) -> str:
        return " ".join(seg["text"] for seg in self.segments if seg.get("text"))


@dataclass
class DocumentStats:
    tokens: List[str]
    unique_tokens: List[str]
    frequency: Counter[str]
    tf_idf: Dict[str, float]
    duration_seconds: float


@dataclass
class ComparisonSummary:
    transcript1: Dict[str, Any]
    transcript2: Dict[str, Any]
    similarity: Dict[str, Any]
    delta: Dict[str, Any]
    top_differences: Dict[str, Any]


class Lemmatizer:
    def __init__(self, language: str):
        self.language = language
        self._nlp = None
        if spacy:
            model_name = {"en": "en_core_web_sm", "nl": "nl_core_news_sm"}.get(language)
            if model_name:
                try:
                    self._nlp = spacy.load(
                        model_name, disable=["parser", "ner", "textcat"]
                    )
                except Exception as exc:  # pragma: no cover - env specific
                    print(f"[warn] Unable to load spaCy model {model_name}: {exc}")
                    self._nlp = None

    def normalise(self, tokens: Sequence[str]) -> List[str]:
        if not tokens:
            return []
        if not self._nlp:
            return [tok.lower() for tok in tokens]
        doc = self._nlp(" ".join(tokens))
        out: List[str] = []
        for token in doc:
            lemma = token.lemma_.lower()
            out.append(lemma if lemma not in ("-PRON-", "") else token.lower_)
        return out


def load_transcript(path: Path) -> Transcript:
    if not path.exists():
        raise FileNotFoundError(f"Transcript not found: {path}")

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = data.get("segments")
        if not isinstance(segments, list):
            raise ValueError(f"Transcript JSON missing 'segments': {path}")
        normalised = [
            {
                "start": float(seg.get("start", 0.0)),
                "end": float(seg.get("end", seg.get("start", 0.0) + 1.0)),
                "text": str(seg.get("text", "")).strip(),
            }
            for seg in segments
            if isinstance(seg, dict) and seg.get("text")
        ]
    else:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        normalised = []
        for idx, line in enumerate(raw.splitlines()):
            stripped = line.strip()
            if not stripped:
                continue
            match = re.match(r"\[(\d{2}:\d{2}:\d{2}(?:\.\d{3})?)\]\s*(.+)", stripped)
            if match:
                timestamp, text = match.groups()
                try:
                    hh, mm, ss = timestamp.split(":")
                    seconds = int(hh) * 3600 + int(mm) * 60 + float(ss)
                except (ValueError, IndexError):
                    seconds = float(idx)
                normalised.append({"start": seconds, "end": seconds + 1, "text": text})
            else:
                normalised.append(
                    {"start": float(idx), "end": float(idx + 1), "text": stripped}
                )

    if not normalised:
        raise ValueError(f"No usable segments in transcript: {path}")
    return Transcript(base=path.stem, segments=normalised)


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def document_stats(
    transcript: Transcript,
    language: str,
    extra_stopwords: Optional[Iterable[str]] = None,
) -> DocumentStats:
    stopwords = set(STOPWORDS.get(language, STOPWORDS["en"]))
    if extra_stopwords:
        stopwords.update({w.lower() for w in extra_stopwords})
    lemmatizer = Lemmatizer(language)

    tokens = tokenize(transcript.text)
    if not tokens:
        return DocumentStats([], [], Counter(), {}, 0.0)

    lemmas = lemmatizer.normalise(tokens)
    filtered = [
        lemma for lemma in lemmas if lemma and lemma not in stopwords and len(lemma) > 2
    ]
    frequency = Counter(filtered)
    unique_tokens = sorted(frequency.keys())

    total_docs = len(transcript.segments)
    doc_freq: Counter[str] = Counter()
    for seg in transcript.segments:
        seg_tokens = {
            lemma
            for lemma in lemmatizer.normalise(tokenize(seg.get("text", "")))
            if lemma in frequency
        }
        doc_freq.update(seg_tokens)

    tf_idf: Dict[str, float] = {}
    for term, tf in frequency.items():
        idf = math.log((1 + total_docs) / (1 + doc_freq[term])) + 1
        tf_idf[term] = tf * idf

    duration = transcript.segments[-1]["end"] - transcript.segments[0]["start"]
    return DocumentStats(
        tokens=filtered,
        unique_tokens=unique_tokens,
        frequency=frequency,
        tf_idf=tf_idf,
        duration_seconds=max(duration, 0.0),
    )


def cosine_similarity(freq_a: Dict[str, float], freq_b: Dict[str, float]) -> float:
    if not freq_a or not freq_b:
        return 0.0
    shared = set(freq_a) & set(freq_b)
    numerator = sum(freq_a[t] * freq_b[t] for t in shared)
    if numerator == 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in freq_a.values()))
    norm_b = math.sqrt(sum(v * v for v in freq_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return numerator / (norm_a * norm_b)


def jaccard_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    inter = set_a & set_b
    return len(inter) / len(union)


def segment_overlap(
    transcript_a: Transcript, transcript_b: Transcript, threshold: float = 0.65
) -> List[Tuple[int, int, float]]:
    overlaps = []
    for idx, seg_a in enumerate(transcript_a.segments):
        text_a = seg_a["text"]
        if not text_a:
            continue
        matcher = SequenceMatcher(None, text_a, "")
        best_score = 0.0
        best_idx = -1
        for jdx, seg_b in enumerate(transcript_b.segments):
            matcher.set_seq2(seg_b["text"])
            score = matcher.ratio()
            if score > best_score:
                best_score = score
                best_idx = jdx
        if best_score >= threshold:
            overlaps.append((idx, best_idx, round(best_score, 3)))
    return overlaps[:50]


def difference_top_terms(
    stats_a: DocumentStats, stats_b: DocumentStats, top_n: int = 15
) -> Dict[str, List[Tuple[str, float]]]:
    tfidf_a = stats_a.tf_idf
    tfidf_b = stats_b.tf_idf
    exclusive_a = sorted(
        ((term, value) for term, value in tfidf_a.items() if term not in tfidf_b),
        key=lambda item: item[1],
        reverse=True,
    )
    exclusive_b = sorted(
        ((term, value) for term, value in tfidf_b.items() if term not in tfidf_a),
        key=lambda item: item[1],
        reverse=True,
    )
    shared = sorted(
        ((term, tfidf_a[term] - tfidf_b[term]) for term in set(tfidf_a) & set(tfidf_b)),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    return {
        "dominant_in_1": exclusive_a[:top_n],
        "dominant_in_2": exclusive_b[:top_n],
        "shared_weight_shift": shared[:top_n],
    }


def build_summary(
    a: Transcript, b: Transcript, stats_a: DocumentStats, stats_b: DocumentStats
) -> ComparisonSummary:
    cosine = cosine_similarity(stats_a.tf_idf, stats_b.tf_idf)
    jaccard = jaccard_similarity(stats_a.unique_tokens, stats_b.unique_tokens)
    seq_ratio = SequenceMatcher(None, a.text, b.text).ratio()
    overlap_segments = segment_overlap(a, b)

    similarity = {
        "cosine": round(cosine, 4),
        "jaccard": round(jaccard, 4),
        "sequence_ratio": round(seq_ratio, 4),
        "overlapping_segments": overlap_segments,
    }

    delta = {
        "token_count_diff": len(stats_a.tokens) - len(stats_b.tokens),
        "unique_token_diff": len(stats_a.unique_tokens) - len(stats_b.unique_tokens),
        "duration_diff": round(stats_a.duration_seconds - stats_b.duration_seconds, 2),
    }

    top_diffs = difference_top_terms(stats_a, stats_b)

    summary = ComparisonSummary(
        transcript1={
            "name": a.base,
            "segments": len(a.segments),
            "tokens": len(stats_a.tokens),
            "unique_tokens": len(stats_a.unique_tokens),
            "duration_seconds": round(stats_a.duration_seconds, 2),
        },
        transcript2={
            "name": b.base,
            "segments": len(b.segments),
            "tokens": len(stats_b.tokens),
            "unique_tokens": len(stats_b.unique_tokens),
            "duration_seconds": round(stats_b.duration_seconds, 2),
        },
        similarity=similarity,
        delta=delta,
        top_differences={
            "dominant_in_1": top_diffs["dominant_in_1"],
            "dominant_in_2": top_diffs["dominant_in_2"],
            "shared_weight_shift": top_diffs["shared_weight_shift"],
        },
    )
    return summary


def write_outputs(
    base: str, summary: ComparisonSummary, language: str
) -> Tuple[Path, Path]:
    payload = {
        "comparison": asdict(summary),
        "language": language,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json_path = OUTPUTS_DIR / f"{base}.comparison.json"
    md_path = OUTPUTS_DIR / f"{base}.comparison.md"

    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        f"# Transcript Comparison: {summary.transcript1['name']} vs {summary.transcript2['name']}",
        "",
        "## Similarity Scores",
        f"- Cosine (TF‑IDF): {summary.similarity['cosine']:.2%}",
        f"- Jaccard (unique tokens): {summary.similarity['jaccard']:.2%}",
        f"- Sequence ratio: {summary.similarity['sequence_ratio']:.2%}",
        "",
        "## High-Level Stats",
        f"- Tokens diff: {summary.delta['token_count_diff']:+}",
        f"- Unique tokens diff: {summary.delta['unique_token_diff']:+}",
        f"- Duration diff (s): {summary.delta['duration_diff']:+.2f}",
        "",
        "## Dominant Terms",
        "### Transcript 1",
    ]

    for term, score in summary.top_differences["dominant_in_1"][:10]:
        lines.append(f"- {term} ({score:.3f})")

    lines.append("")
    lines.append("### Transcript 2")
    for term, score in summary.top_differences["dominant_in_2"][:10]:
        lines.append(f"- {term} ({score:.3f})")

    lines.append("")
    lines.append("### Shared weight shift")
    for term, delta in summary.top_differences["shared_weight_shift"][:10]:
        lines.append(f"- {term} ({delta:+.3f})")

    overlaps = summary.similarity["overlapping_segments"]
    if overlaps:
        lines.extend(["", "## Overlapping Segments (index1, index2, score)"])
        for idx1, idx2, score in overlaps[:20]:
            lines.append(f"- {idx1} ⟷ {idx2} ({score:.2f})")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two transcripts with robust metrics."
    )
    parser.add_argument(
        "transcript1", help="First transcript file (path or relative to transcripts/)."
    )
    parser.add_argument(
        "transcript2", help="Second transcript file (path or relative to transcripts/)."
    )
    parser.add_argument(
        "--lang",
        choices=["en", "nl"],
        default="en",
        help="Language for stopwords (default: en).",
    )
    parser.add_argument("--output", help="Custom base name for output files.")
    parser.add_argument(
        "--extra-stopwords",
        nargs="*",
        default=[],
        help="Additional stopwords to ignore.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    try:
        if not TRANSCRIPTS_DIR.exists():
            raise FileNotFoundError(f"Missing folder: {TRANSCRIPTS_DIR.resolve()}")

        def resolve(path_str: str) -> Path:
            path = Path(path_str)
            return path if path.is_absolute() else (TRANSCRIPTS_DIR / path)

        transcript_a = load_transcript(resolve(args.transcript1))
        transcript_b = load_transcript(resolve(args.transcript2))

        stats_a = document_stats(transcript_a, args.lang, args.extra_stopwords)
        stats_b = document_stats(transcript_b, args.lang, args.extra_stopwords)

        summary = build_summary(transcript_a, transcript_b, stats_a, stats_b)

        base = args.output or f"{transcript_a.base}_vs_{transcript_b.base}"
        json_path, md_path = write_outputs(base, summary, args.lang)

        print(f"[compare] JSON -> {json_path}")
        print(f"[compare] Markdown -> {md_path}")
        print(f"[compare] Cosine similarity: {summary.similarity['cosine']:.2%}")

    except Exception as exc:
        print(f"[error] {exc}")
        if not isinstance(exc, (FileNotFoundError, ValueError)):
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
