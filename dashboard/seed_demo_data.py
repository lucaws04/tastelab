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
import re
import sys
from collections import Counter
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
        "mood": "happy",
    },
    {
        "title": "Chocolate pairing",
        "tags": "chocolate,pairing,sensory",
        "participants": 4,
        "minutes": 18,
        "days_ago": 12,
        "product": "chocolate",
        "samples": ["the milk chocolate", "the 70% bar", "the sea salt bar"],
        "mood": "curious",
    },
    {
        "title": "Sparkling water blind test",
        "tags": "water,blind test",
        "participants": 6,
        "minutes": 15,
        "days_ago": 30,
        "product": "sparkling water",
        "samples": ["sample A", "sample B", "sample C"],
        "mood": "confused",
    },
    {
        "title": "Bread texture study",
        "tags": "bread,texture,sensory",
        "participants": 4,
        "minutes": 21,
        "days_ago": 45,
        "product": "bread",
        "samples": ["the sourdough", "the whole wheat", "the gluten-free loaf"],
        "mood": "confident",
    },
    {
        "title": "Sports drink comparison",
        "tags": "drinks,comparison",
        "participants": 5,
        "minutes": 12,
        "days_ago": 70,
        "product": "sports drink",
        "samples": ["the citrus drink", "the berry drink", "the sugar-free drink"],
        "mood": "surprised",
        "status": "Archived",
    },
]

# (sentence, main emotion, second emotion or None, sentiment score from -1 to 1)
LINES = [
    ("Okay, let's start with {sample}.", "neutral", None, 0.0),
    ("The smell of {sample} is really strong.", "surprised", "curious", 0.1),
    ("I think {sample} tastes a bit bitter.", "disgusted", None, -0.4),
    ("Oh, this one is much sweeter than I expected.", "surprised", "happy", 0.4),
    ("Can I have some water before the next one?", "neutral", None, 0.0),
    ("Is {sample} the same as the first one?", "curious", "confused", 0.0),
    ("I really like the texture of this {product}.", "happy", None, 0.8),
    ("Hmm, I'm not sure what to think of {sample}.", "confused", None, -0.1),
    ("That aftertaste stays for a long time.", "disgusted", "surprised", -0.3),
    ("I would buy {sample}, honestly.", "happy", "confident", 0.7),
    ("Which one was the cheapest?", "curious", None, 0.0),
    ("This reminds me of the {product} my parents used to buy.", "happy", None, 0.6),
    ("The second sample was better than this one.", "confident", None, 0.3),
    ("I don't like {sample} at all.", "disgusted", None, -0.8),
    ("Let's write down the scores before we forget.", "neutral", None, 0.1),
    ("Could you repeat the question about {sample}?", "confused", None, -0.1),
    ("It feels lighter than the others.", "neutral", "curious", 0.1),
    ("I'd give {sample} a seven out of ten.", "confident", None, 0.5),
    ("Wait, how was {sample} made?", "curious", "surprised", 0.1),
    ("That's a lot better than I thought it would be.", "surprised", "happy", 0.6),
    ("Honestly, {sample} is my favourite so far.", "happy", "confident", 0.8),
    ("I can't really taste a difference between these two.", "confused", None, -0.2),
    ("Do we score the smell and the taste separately?", "curious", "confused", 0.0),
    ("That one leaves a dry feeling in my mouth.", "disgusted", None, -0.5),
    ("I'm pretty sure {sample} has the most flavour.", "confident", None, 0.4),
    ("Nice, that one is really smooth.", "happy", None, 0.7),
]

STOPWORDS = set(
    "a about all and are as at be before but can could do don't first for from had "
    "has have how i i'd i'm is it it's just let's me more most much my next not of oh "
    "okay on one or really so than that that's the these they think this those to too "
    "two used was we were what which with would you".split()
)


def pick_lines(rng, mood, count):
    """Pick sentences without repeating one until all have been used."""
    picked, pool = [], []
    mood_lines = [line for line in LINES if line[1] == mood]
    while len(picked) < count:
        if not pool:
            pool = LINES[:]
            rng.shuffle(pool)
        line = rng.choice(mood_lines) if rng.random() < 0.3 else pool.pop()
        if picked and line == picked[-1]:
            continue
        picked.append(line)
    return picked


def build_transcript(rng, session, duration_seconds):
    """Create transcript segments that cover the whole session."""
    times = []
    time = 5.0
    while time < duration_seconds - 20:
        length = rng.uniform(6, 22)
        times.append((round(time, 2), round(min(time + length, duration_seconds), 2)))
        time += length + rng.uniform(1, 25)

    segments, seen = [], set()
    for index, ((start, end), line) in enumerate(
        zip(times, pick_lines(rng, session["mood"], len(times) * 2))
    ):
        template, emotion, second, score = line
        text = template.format(sample=rng.choice(session["samples"]), product=session["product"])
        if text in seen:  # try another sample so the same sentence doesn't come back
            text = template.format(sample=rng.choice(session["samples"]), product=session["product"])
        seen.add(text)
        label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
        segments.append({
            "index": index,
            "start": start,
            "end": end,
            "template": template,
            "text": text,
            "emotion": emotion,
            "second": second,
            "label": label,
            "score": score,
            "confidence": round(rng.uniform(0.55, 0.95), 2),
        })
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


def word_stats(segments):
    words = [w for seg in segments for w in re.findall(r"[a-z0-9%'-]+", seg["text"].lower())]
    keywords = Counter(w for w in words if w not in STOPWORDS and len(w) > 2)
    return words, keywords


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
    counts = Counter(seg["emotion"] for seg in segments)
    percentages = {e: round(100 * n / len(segments), 1) for e, n in counts.items()}
    dominant = counts.most_common(1)[0][0]
    words, keywords = word_stats(segments)
    diversity = round(len(set(words)) / len(words), 2)

    analysis = NlpAnalysis(
        source_filename="synthetic demo data",
        generated_at=start_time + timedelta(hours=2),
        analyzed_at=start_time + timedelta(hours=2),
        model_used="synthetic demo data",
        total_segments=len(segments),
        reading_time_minutes=round(len(words) / 200, 1),
        word_count=len(words),
        unique_words_count=len(set(words)),
        lexical_diversity=diversity,
        dominant_emotion=dominant,
    )
    analysis.emotion_data = EmotionData(
        emotion_percentages=percentages,
        emotion_counts=dict(counts),
        primary_emotion_counts=dict(counts),
        emotion_transitions={},
        stability_score=round(rng.uniform(0.4, 0.8), 2),
    )
    analysis.transcript_summary = TranscriptSummary(
        summary=(
            f"Synthetic demo data. {session['participants']} participants compared "
            f"{', '.join(session['samples'][:-1])} and {session['samples'][-1]}, and talked "
            f"about taste, smell and texture. The most common emotion was {dominant}, and the "
            "group asked a few questions about the samples and the scoring."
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
    top = keywords.most_common(12)
    for rank, (word, count) in enumerate(top, start=1):
        analysis.keywords.append(Keyword(
            text=word,
            rank=rank,
            value=count,
            tf_idf_score=round(count / len(words), 3),
            relevance_score=round(count / top[0][1], 2),
        ))
    asked = set()
    for seg in segments:
        if seg["text"].endswith("?") and seg["text"] not in asked:
            asked.add(seg["text"])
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

    # Highlights: the two strongest positive and the two strongest negative
    # opinions (different sentences), in the order they were said
    strongest = []
    for sign in (1, -1):
        used = set()
        for seg in sorted(segments, key=lambda s: s["score"] * sign, reverse=True):
            if seg["score"] * sign > 0 and seg["template"] not in used:
                strongest.append(seg)
                used.add(seg["template"])
            if len(used) == 2:
                break
    mixed = [seg for seg in segments if seg["second"]][:4]

    analysis.text_insights = TextInsight(
        top_bigrams=[["the", "sample"], ["the", "taste"]],
        top_trigrams=[["the", "first", "one"]],
        important_sentences=[seg["text"] for seg in sorted(strongest, key=lambda s: s["start"])],
        avg_sentence_length=round(len(words) / len(segments), 1),
        avg_word_length=round(sum(len(w) for w in words) / len(words), 1),
        action_items=["Write down the scores before the next sample.",
                      "Ask about the price of the favourite sample."],
        multi_emotion_segments=[
            {"start_time": seg["start"], "emotions": [seg["emotion"], seg["second"]],
             "text_snippet": seg["text"]}
            for seg in mixed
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
