"""
Fill the dashboard database with synthetic demo data.

The real experiment data came from the BUas MinIO server and contains personal
data, so it is not part of this repository. This script creates a demo account
and a few invented taste-test sessions instead, so every page of the dashboard
has something to show. All transcripts, emotions and tracking data are made up.

Usage (from the dashboard folder):
    python seed_demo_data.py

Running it again replaces the demo experiments; other data is left alone.
"""

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from werkzeug.security import generate_password_hash  # noqa: E402

from main import app  # noqa: E402
from models import (  # noqa: E402
    DetectedAction,
    DetectedQuestion,
    EmotionData,
    Experiment,
    Keyword,
    NlpAnalysis,
    TextInsight,
    TimelineSegment,
    TrackingAnalysis,
    TranscriptSummary,
    User,
    db,
)

DEMO_EMAIL = "demo@example.com"
DEMO_PASSWORD = "demo1234"
DEMO_PREFIX = "Demo: "
CAMERAS = ["CAM_01", "CAM_02", "CAM_03", "CAM_04"]

SESSIONS = [
    {
        "title": "Coffee tasting",
        "tags": "coffee,sensory,blind test",
        "participants": 5,
        "minutes": 24,
        "days_ago": 3,
        "product": "coffee",
        "samples": ["the light roast", "the dark roast", "the decaf"],
        "dominant": "happy",
    },
    {
        "title": "Chocolate pairing",
        "tags": "chocolate,pairing,sensory",
        "participants": 4,
        "minutes": 18,
        "days_ago": 12,
        "product": "chocolate",
        "samples": ["the milk chocolate", "the 70% bar", "the sea salt bar"],
        "dominant": "curious",
    },
    {
        "title": "Sparkling water blind test",
        "tags": "water,blind test",
        "participants": 6,
        "minutes": 15,
        "days_ago": 30,
        "product": "sparkling water",
        "samples": ["sample A", "sample B", "sample C"],
        "dominant": "neutral",
    },
    {
        "title": "Bread texture study",
        "tags": "bread,texture,sensory",
        "participants": 4,
        "minutes": 21,
        "days_ago": 45,
        "product": "bread",
        "samples": ["the sourdough", "the whole wheat", "the gluten-free loaf"],
        "dominant": "confident",
    },
    {
        "title": "Sports drink comparison",
        "tags": "drinks,comparison",
        "participants": 5,
        "minutes": 12,
        "days_ago": 70,
        "product": "sports drink",
        "samples": ["the citrus drink", "the berry drink", "the sugar-free drink"],
        "dominant": "surprised",
        "status": "Archived",
    },
]

EMOTIONS = ["happy", "neutral", "curious", "surprised", "confused", "disgusted", "confident"]

LINES = [
    "Okay, let's start with {sample}.",
    "The smell of {sample} is quite strong.",
    "I think {sample} tastes a bit bitter.",
    "This one is sweeter than I expected.",
    "Can I have some water before the next one?",
    "Is {sample} the same as the first one?",
    "I really like the texture of this {product}.",
    "Hmm, I'm not sure what to think of {sample}.",
    "That aftertaste stays for a long time.",
    "I would buy {sample}, honestly.",
    "Which one was the cheapest?",
    "This reminds me of the {product} my parents used to buy.",
    "The second sample was better than this one.",
    "I don't like {sample} at all.",
    "Let's write down the scores before we forget.",
    "Could you repeat the question about {sample}?",
    "It feels lighter than the others.",
    "I'd give {sample} a seven out of ten.",
]

KEYWORD_POOL = ["taste", "sample", "sweet", "bitter", "texture", "smell", "aftertaste",
                "score", "price", "favourite", "strong", "light", "water", "buy", "second"]


def build_transcript(rng, session, duration_seconds):
    """Create timeline segments that cover the whole session."""
    segments = []
    time = 5.0
    index = 0
    while time < duration_seconds - 20:
        length = rng.uniform(6, 22)
        text = rng.choice(LINES).format(sample=rng.choice(session["samples"]),
                                        product=session["product"])
        emotion = session["dominant"] if rng.random() < 0.35 else rng.choice(EMOTIONS)
        score = round(rng.uniform(-0.6, 0.9), 2)
        label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
        segments.append({
            "index": index,
            "start": round(time, 2),
            "end": round(min(time + length, duration_seconds), 2),
            "text": text,
            "emotion": emotion,
            "label": label,
            "score": score,
            "confidence": round(rng.uniform(0.55, 0.95), 2),
        })
        time += length + rng.uniform(1, 25)
        index += 1
    return segments


def build_tracking(rng, session, start_time, duration_seconds):
    """Create person visits per camera in the format the dashboard reads."""
    people = []
    for number in range(1, session["participants"] + 1):
        visits = []
        cursor = rng.uniform(0, 60)
        while cursor < duration_seconds - 30:
            stay = rng.uniform(40, 240)
            visit_end = min(cursor + stay, duration_seconds)
            visits.append({
                "camera_id": rng.choice(CAMERAS),
                "timestamp_in": (start_time + timedelta(seconds=cursor)).isoformat(),
                "timestamp_out": (start_time + timedelta(seconds=visit_end)).isoformat(),
                "avg_confidence": round(rng.uniform(0.72, 0.96), 2),
            })
            cursor = visit_end + rng.uniform(5, 45)
        people.append({"person_id": f"P{number:03d}", "visits": visits})
    return {"people": people}


def emotion_percentages(segments):
    counts = {}
    for seg in segments:
        counts[seg["emotion"]] = counts.get(seg["emotion"], 0) + 1
    total = sum(counts.values())
    percentages = {emotion: round(100 * n / total, 1) for emotion, n in counts.items()}
    return counts, percentages


def create_session(rng, session):
    duration_seconds = session["minutes"] * 60
    start_time = (datetime.now() - timedelta(days=session["days_ago"])).replace(
        hour=rng.choice([10, 11, 13, 14, 15]), minute=0, second=0, microsecond=0
    )

    experiment = Experiment(
        title=DEMO_PREFIX + session["title"],
        description=None,
        date=start_time,
        tags=session["tags"],
        participant_count=session["participants"],
        duration=session["minutes"],
        duration_seconds=duration_seconds,
        status=session.get("status", "Completed"),
    )

    segments = build_transcript(rng, session, duration_seconds)
    counts, percentages = emotion_percentages(segments)
    words = sum(len(seg["text"].split()) for seg in segments)

    analysis = NlpAnalysis(
        source_filename="synthetic demo data",
        generated_at=start_time + timedelta(hours=2),
        analyzed_at=start_time + timedelta(hours=2),
        model_used="synthetic demo data",
        total_segments=len(segments),
        reading_time_minutes=round(words / 200, 1),
        word_count=words,
        unique_words_count=int(words * 0.45),
        lexical_diversity=0.45,
        dominant_emotion=max(counts, key=counts.get),
    )
    analysis.emotion_data = EmotionData(
        emotion_percentages=percentages,
        emotion_counts=counts,
        primary_emotion_counts=counts,
        emotion_transitions={},
        stability_score=round(rng.uniform(0.4, 0.8), 2),
    )
    analysis.transcript_summary = TranscriptSummary(
        summary=(
            f"Synthetic demo data. {session['participants']} participants compared "
            f"{', '.join(session['samples'])} and discussed taste, smell and texture. "
            f"Most comments were {session['dominant']}, and the group asked a few "
            "questions about the samples and the scoring."
        ),
        length_profile="short",
        num_segments=len(segments),
    )
    for seg in segments:
        analysis.timeline_segments.append(TimelineSegment(
            segment_index=seg["index"],
            start_time=seg["start"],
            end_time=seg["end"],
            duration=round(seg["end"] - seg["start"], 2),
            text_content=seg["text"],
            primary_emotion=seg["emotion"],
            sentiment_label=seg["label"],
            sentiment_score=seg["score"],
            confidence_score=seg["confidence"],
            emotion_vector={seg["emotion"]: seg["confidence"]},
        ))
    for rank, word in enumerate(rng.sample(KEYWORD_POOL, 12), start=1):
        analysis.keywords.append(Keyword(
            text=word,
            rank=rank,
            value=max(2, 20 - rank + rng.randint(0, 4)),
            tf_idf_score=round(rng.uniform(0.1, 0.6), 3),
            relevance_score=round(1 - rank / 15, 2),
        ))
    questions = [seg for seg in segments if seg["text"].endswith("?")]
    for seg in questions:
        analysis.questions.append(DetectedQuestion(
            question_text=seg["text"],
            pattern_matched="ends with question mark",
            position_index=seg["index"],
            confidence=seg["confidence"],
        ))
    analysis.actions.append(DetectedAction(
        action_text="Let's write down the scores before we forget.",
        pattern_matched="let's",
        position_index=len(segments) // 2,
        confidence=0.8,
    ))
    analysis.text_insights = TextInsight(
        top_bigrams=[["the", "sample"], ["the", "taste"]],
        top_trigrams=[["the", "first", "one"]],
        important_sentences=[seg["text"] for seg in segments[:4]],
        avg_sentence_length=round(words / max(len(segments), 1), 1),
        avg_word_length=4.3,
        action_items=["Write down the scores before the next sample.",
                      "Ask about the price of the favourite sample."],
        multi_emotion_segments=[
            {"start_time": seg["start"], "emotions": [seg["emotion"], "neutral"],
             "text_snippet": seg["text"]}
            for seg in segments[1:4]
        ],
    )

    experiment.nlp_analysis = analysis
    experiment.tracking_analysis = TrackingAnalysis(
        source_filename="synthetic demo data",
        created_at=start_time + timedelta(hours=3),
        detections=build_tracking(rng, session, start_time, duration_seconds),
    )
    experiment.sync_from_analysis()
    experiment.description = analysis.transcript_summary.summary
    return experiment


def main():
    rng = random.Random(42)
    with app.app_context():
        db.create_all()

        if not User.query.filter_by(email=DEMO_EMAIL).first():
            db.session.add(User(
                email=DEMO_EMAIL,
                first_name="Demo",
                last_name="User",
                password=generate_password_hash(DEMO_PASSWORD, method="pbkdf2:sha256"),
            ))

        for old in Experiment.query.filter(Experiment.title.like(DEMO_PREFIX + "%")).all():
            db.session.delete(old)
        db.session.flush()

        for session in SESSIONS:
            db.session.add(create_session(rng, session))
        db.session.commit()

        print(f"Added {len(SESSIONS)} demo experiments to {db.engine.url.render_as_string(hide_password=True)}")
        print(f"Log in with {DEMO_EMAIL} / {DEMO_PASSWORD}")


if __name__ == "__main__":
    main()
