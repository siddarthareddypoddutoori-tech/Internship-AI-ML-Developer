"""Train and evaluate the Doubt Router text classifier.

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "doubts.csv"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODEL_PATH = MODELS_DIR / "doubt_router.joblib"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.png"

TOPIC_ORDER = ["Python basics", "DSA", "Aptitude"]
RANDOM_STATE = 42
TEST_SIZE = 0.25


def build_primary_pipeline() -> Pipeline:
    """Build the primary TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Build baseline and comparison pipelines evaluated on the same split."""
    return {
        "TF-IDF (word) + LogReg": build_primary_pipeline(),
        "TF-IDF (word) + MultinomialNB": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        stop_words="english",
                        min_df=1,
                    ),
                ),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "TF-IDF (word+char) + LogReg": Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(
                                    lowercase=True,
                                    ngram_range=(1, 2),
                                    sublinear_tf=True,
                                    stop_words="english",
                                    min_df=1,
                                ),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    sublinear_tf=True,
                                    min_df=2,
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=2.0,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the labelled student doubts dataset."""
    df = pd.read_csv(path)
    required_cols = {"question", "topic"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["question", "topic"]).copy()
    df["question"] = df["question"].astype(str).str.strip()
    df["topic"] = df["topic"].astype(str).str.strip()

    unknown_topics = set(df["topic"].unique()) - set(TOPIC_ORDER)
    if unknown_topics:
        raise ValueError(f"Unexpected topic labels: {sorted(unknown_topics)}")

    dupes = df["question"].duplicated().sum()
    if dupes:
        raise ValueError(f"Dataset contains {dupes} duplicate questions.")

    return df


def save_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    output_path: Path,
    accuracy: float,
) -> None:
    """Save a crisp annotated confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=180)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=cm.max())
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Topic",
        xlabel="Predicted Topic",
    )
    ax.set_title(
        f"Confusion Matrix — Held-Out Test Split (Accuracy: {accuracy:.1%})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.xaxis.label.set_fontsize(10.5)
    ax.yaxis.label.set_fontsize(10.5)
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=9.5)
    plt.setp(ax.get_yticklabels(), fontsize=9.5)

    row_sums = cm.sum(axis=1, keepdims=True)
    threshold = cm.max() * 0.6
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / row_sums[i, 0]) * 100 if row_sums[i, 0] else 0.0
            text_color = "white" if count > threshold else "#0F172A"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.0f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_model_comparison(
    comparison: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save a bar chart comparing held-out accuracy and 5-fold CV score."""
    names = [row["model"] for row in comparison]
    test_scores = [row["test_accuracy"] for row in comparison]
    cv_means = [row["cv_mean"] for row in comparison]
    cv_stds = [row["cv_std"] for row in comparison]

    x = np.arange(len(names))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=180)
    b1 = ax.bar(
        x - width / 2,
        test_scores,
        width,
        label="Held-out Test Accuracy",
        color="#2563EB",
    )
    b2 = ax.bar(
        x + width / 2,
        cv_means,
        width,
        yerr=cv_stds,
        capsize=4,
        label="5-Fold CV Accuracy (± std)",
        color="#0D9488",
    )

    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Accuracy", fontsize=10.5)
    ax.set_title("Model Comparison on Doubt Routing Dataset", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8, loc="lower right")

    for bar in b1:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="#1E293B",
        )
    for bar, err in zip(b2, cv_stds):
        height = bar.get_height()
        ax.annotate(
            f"{height:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, height + err),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="#1E293B",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def explain_single_prediction(pipeline: Pipeline, question: str, predicted_topic: str) -> list[dict[str, Any]]:
    """Return top positive TF-IDF feature contributions for a prediction."""
    tfidf: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = np.array(tfidf.get_feature_names_out())
    vec = tfidf.transform([question])
    class_idx = list(clf.classes_).index(predicted_topic)
    coefs = clf.coef_[class_idx]

    nonzero_idx = vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return []

    contributions = vec.toarray()[0, nonzero_idx] * coefs[nonzero_idx]
    ranked = sorted(
        zip(feature_names[nonzero_idx], contributions),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"term": str(term), "contribution": round(float(score), 4)}
        for term, score in ranked[:6]
        if score > 0
    ]


def train_and_evaluate() -> dict[str, Any]:
    """Run full training, cross-validation, evaluation, and artifact saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    X = df["question"].tolist()
    y = df["topic"].tolist()

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df["id"].tolist() if "id" in df.columns else list(range(len(df))),
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_pipelines()
    comparison: list[dict[str, Any]] = []
    primary_model: Pipeline | None = None

    for name, pipe in candidates.items():
        cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        test_acc = float(accuracy_score(y_test, preds))
        test_f1 = float(f1_score(y_test, preds, average="macro"))
        comparison.append(
            {
                "model": name,
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "cv_mean": round(float(cv_scores.mean()), 4),
                "cv_std": round(float(cv_scores.std()), 4),
                "cv_scores": [round(float(s), 4) for s in cv_scores],
            }
        )
        if name == "TF-IDF (word) + LogReg":
            primary_model = pipe

    assert primary_model is not None

    y_pred = primary_model.predict(X_test)
    y_proba = primary_model.predict_proba(X_test)
    classes = list(primary_model.classes_)

    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=TOPIC_ORDER)
    report = classification_report(
        y_test,
        y_pred,
        labels=TOPIC_ORDER,
        output_dict=True,
        zero_division=0,
    )

    # Collect misclassified held-out examples honestly.
    errors: list[dict[str, Any]] = []
    for sample_id, question, true_label, pred_label, probs in zip(
        idx_test, X_test, y_test, y_pred, y_proba
    ):
        if true_label != pred_label:
            prob_map = {
                cls: round(float(prob), 4) for cls, prob in zip(classes, probs)
            }
            errors.append(
                {
                    "id": int(sample_id),
                    "question": question,
                    "true_topic": true_label,
                    "predicted_topic": pred_label,
                    "probabilities": prob_map,
                    "top_predicted_terms": explain_single_prediction(
                        primary_model, question, pred_label
                    ),
                }
            )

    # Top learned keywords per class for interpretability.
    tfidf: TfidfVectorizer = primary_model.named_steps["tfidf"]
    clf: LogisticRegression = primary_model.named_steps["clf"]
    feature_names = np.array(tfidf.get_feature_names_out())
    top_keywords: dict[str, list[str]] = {}
    for cls in TOPIC_ORDER:
        cls_idx = list(clf.classes_).index(cls)
        top_idx = np.argsort(clf.coef_[cls_idx])[-10:][::-1]
        top_keywords[cls] = [str(feature_names[i]) for i in top_idx]

    # Save artifacts.
    joblib.dump(primary_model, MODEL_PATH)
    save_confusion_matrix(cm, TOPIC_ORDER, CONFUSION_MATRIX_PATH, accuracy)
    save_model_comparison(comparison, MODEL_COMPARISON_PATH)

    metrics: dict[str, Any] = {
        "model_name": "TF-IDF (word 1-2 grams) + Logistic Regression",
        "dataset_size": int(len(df)),
        "class_counts": {k: int(v) for k, v in df["topic"].value_counts().to_dict().items()},
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_size_ratio": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "topic_order": TOPIC_ORDER,
        "test_accuracy": round(accuracy, 4),
        "test_macro_f1": round(macro_f1, 4),
        "cv_5fold_mean": comparison[0]["cv_mean"],
        "cv_5fold_std": comparison[0]["cv_std"],
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "model_comparison": comparison,
        "misclassified_count": len(errors),
        "misclassified_examples": errors,
        "top_keywords": top_keywords,
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Dataset: {len(df)} questions ({len(X_train)} train / {len(X_test)} test)")
    print(f"Primary model held-out accuracy: {accuracy:.4f} ({int(round(accuracy * len(y_test)))}/{len(y_test)})")
    print(f"Primary model macro F1:          {macro_f1:.4f}")
    print(f"Primary model 5-fold CV:         {comparison[0]['cv_mean']:.4f} +/- {comparison[0]['cv_std']:.4f}")
    print(f"Misclassified test examples:     {len(errors)}")
    for err in errors:
        print(
            f"  [ID {err['id']}] True={err['true_topic']} | Pred={err['predicted_topic']} | "
            f"{err['question']}"
        )
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved confusion matrix to {CONFUSION_MATRIX_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
