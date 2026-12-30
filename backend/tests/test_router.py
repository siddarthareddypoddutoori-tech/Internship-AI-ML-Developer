"""Automated checks for the Doubt Router dataset, model, route() API, and FastAPI backend."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.router import MODEL_PATH, TOPIC_ORDER, route, route_with_details
from src.train import CONFUSION_MATRIX_PATH, DATA_PATH, METRICS_PATH


def test_dataset_meets_requirements() -> None:
    assert DATA_PATH.exists()
    df = pd.read_csv(DATA_PATH)
    assert len(df) >= 60
    assert {"question", "topic"}.issubset(df.columns)
    assert df["question"].isna().sum() == 0
    assert df["topic"].isna().sum() == 0
    assert df["question"].duplicated().sum() == 0

    counts = df["topic"].value_counts().to_dict()
    for topic in TOPIC_ORDER:
        assert counts.get(topic, 0) >= 20


def test_artifacts_exist() -> None:
    assert Path(MODEL_PATH).exists()
    assert Path(METRICS_PATH).exists()
    assert Path(CONFUSION_MATRIX_PATH).exists()


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How do I catch a KeyError and ValueError in Python using try except?", "Python basics"),
        ("What is the difference between a list and tuple in Python?", "Python basics"),
        ("Explain Dijkstra shortest path algorithm and priority queue complexity", "DSA"),
        ("How do I detect a cycle in a linked list with fast and slow pointers?", "DSA"),
        ("Two trains move toward each other at 40 km/h and 60 km/h. When do they meet?", "Aptitude"),
        ("What is the compound interest on Rs 10000 at 10% per annum for 2 years?", "Aptitude"),
    ],
)
def test_route_clear_examples(question: str, expected: str) -> None:
    assert route(question) == expected


def test_route_with_details_schema() -> None:
    result = route_with_details("How does a hash table handle collisions?")
    assert result["topic"] in TOPIC_ORDER
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"].keys()) == set(TOPIC_ORDER)
    assert abs(sum(result["probabilities"].values()) - 1.0) < 0.01


def test_route_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        route("")
    with pytest.raises(ValueError):
        route("   \n\t  ")
    with pytest.raises(ValueError):
        route(None)  # type: ignore[arg-type]


def test_api_health_and_metrics() -> None:
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert metrics_res.json()["dataset_size"] >= 60

    cm_res = client.get("/metrics/confusion-matrix")
    assert cm_res.status_code == 200
    assert cm_res.headers["content-type"] == "image/png"


def test_api_route_single_and_batch() -> None:
    client = TestClient(app)
    single = client.post(
        "/route",
        json={"question": "What is the time complexity of binary search?"},
    )
    assert single.status_code == 200
    data = single.json()
    assert data["topic"] == "DSA"
    assert set(data["probabilities"].keys()) == set(TOPIC_ORDER)

    bad = client.post("/route", json={"question": "   "})
    assert bad.status_code == 400

    batch = client.post(
        "/route/batch",
        json={
            "questions": [
                "How do I catch a ValueError in Python?",
                "Two trains move toward each other at 40 km/h and 60 km/h.",
            ]
        },
    )
    assert batch.status_code == 200
    assert len(batch.json()["results"]) == 2
