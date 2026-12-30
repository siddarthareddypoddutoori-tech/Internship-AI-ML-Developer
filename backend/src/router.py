"""Inference interface for routing student doubts to course topics.

Primary deliverable function:
    route(question: str) -> str
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "doubt_router.joblib"
TOPIC_ORDER = ["Python basics", "DSA", "Aptitude"]


@lru_cache(maxsize=1)
def _load_model() -> Pipeline:
    """Load the trained doubt router pipeline from disk (cached)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `python -m src.train` first to train and save the model."
        )
    return joblib.load(MODEL_PATH)


def _validate_question(question: str) -> str:
    if not isinstance(question, str):
        raise ValueError("Question must be a string.")
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must not be empty.")
    return cleaned


def route(question: str) -> str:
    """Classify a student's question into one of three topics.

    Args:
        question: Raw student doubt text.

    Returns:
        One of: "Python basics", "DSA", or "Aptitude".
    """
    cleaned = _validate_question(question)
    model = _load_model()
    return str(model.predict([cleaned])[0])


def route_with_details(question: str) -> dict[str, Any]:
    """Classify a question and return probabilities plus top contributing terms."""
    cleaned = _validate_question(question)
    model = _load_model()

    probs = model.predict_proba([cleaned])[0]
    classes = [str(c) for c in model.classes_]
    prob_map = {cls: float(prob) for cls, prob in zip(classes, probs)}
    ordered_probs = {topic: prob_map.get(topic, 0.0) for topic in TOPIC_ORDER}

    predicted_topic = max(ordered_probs, key=ordered_probs.get)
    confidence = ordered_probs[predicted_topic]

    top_terms: list[dict[str, Any]] = []
    if "tfidf" in model.named_steps and "clf" in model.named_steps:
        tfidf: TfidfVectorizer = model.named_steps["tfidf"]
        clf: LogisticRegression = model.named_steps["clf"]
        feature_names = np.array(tfidf.get_feature_names_out())
        vec = tfidf.transform([cleaned])
        nonzero_idx = vec.nonzero()[1]
        if len(nonzero_idx) > 0:
            cls_idx = classes.index(predicted_topic)
            scores = vec.toarray()[0, nonzero_idx] * clf.coef_[cls_idx, nonzero_idx]
            ranked = sorted(
                zip(feature_names[nonzero_idx], scores),
                key=lambda item: item[1],
                reverse=True,
            )
            top_terms = [
                {"term": str(term), "weight": round(float(score), 4)}
                for term, score in ranked[:6]
                if score > 0
            ]

    return {
        "question": cleaned,
        "topic": predicted_topic,
        "confidence": round(confidence, 4),
        "probabilities": {k: round(v, 4) for k, v in ordered_probs.items()},
        "top_terms": top_terms,
        "known_vocabulary_match": len(top_terms) > 0,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m src.router "Your student doubt here"')
        sys.exit(1)
    query = " ".join(sys.argv[1:])
    result = route_with_details(query)
    print(f"Topic:      {result['topic']}")
    print(f"Confidence: {result['confidence']:.1%}")
    print(f"Breakdown:  {result['probabilities']}")
