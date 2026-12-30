"""One-page Streamlit frontend for the Doubt Router.

Communicates with the FastAPI backend over HTTP using `BACKEND_URL`
(defaults to http://127.0.0.1:8000 for local development).
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

TOPIC_ORDER = ["Python basics", "DSA", "Aptitude"]

TOPIC_COLORS: dict[str, dict[str, str]] = {
    "Python basics": {"fg": "#1D4ED8", "bg": "#DBEAFE", "bar": "#2563EB", "desc": "Syntax, built-ins, errors, I/O, OOP"},
    "DSA": {"fg": "#6D28D9", "bg": "#EDE9FE", "bar": "#7C3AED", "desc": "Complexity, trees, graphs, DP, arrays"},
    "Aptitude": {"fg": "#0F766E", "bg": "#CCFBF1", "bar": "#0D9488", "desc": "Quant, probability, series, logic, ratios"},
}

EXAMPLE_QUESTIONS: list[tuple[str, str]] = [
    ("Why do I get a KeyError when accessing a missing dict key?", "Python basics"),
    ("How does sliding window find the longest substring without repeats?", "DSA"),
    ("A train 150m long crosses a pole in 10s. What is its speed?", "Aptitude"),
    ("Why did my recursive function hit RecursionError in Python?", "Boundary"),
    ("How many handshakes occur among 10 people in a room?", "Boundary"),
    ("Why is checking x in a list slower than x in a set?", "Boundary"),
]


def _normalize_backend_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if not url:
        return "http://127.0.0.1:8000"
    if not (url.startswith("http://") or url.startswith("https://")):
        return f"http://{url}"
    return url


BACKEND_URL = _normalize_backend_url(os.getenv("BACKEND_URL", "http://127.0.0.1:8000"))
REQUEST_TIMEOUT = 15

st.set_page_config(
    page_title="Doubt Router — Student Question Classifier",
    page_icon="🧭",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def api_health() -> bool:
    try:
        res = requests.get(f"{BACKEND_URL}/health", timeout=4)
        return res.status_code == 200
    except requests.RequestException:
        return False


def api_route(question: str) -> dict[str, Any]:
    res = requests.post(
        f"{BACKEND_URL}/route",
        json={"question": question},
        timeout=REQUEST_TIMEOUT,
    )
    if res.status_code >= 400:
        detail = res.json().get("detail", res.text)
        raise RuntimeError(f"API error ({res.status_code}): {detail}")
    return res.json()


def api_route_batch(questions: list[str]) -> list[dict[str, Any]]:
    res = requests.post(
        f"{BACKEND_URL}/route/batch",
        json={"questions": questions},
        timeout=30,
    )
    if res.status_code >= 400:
        detail = res.json().get("detail", res.text)
        raise RuntimeError(f"API error ({res.status_code}): {detail}")
    return res.json()["results"]


@st.cache_data(ttl=120, show_spinner=False)
def api_metrics() -> dict[str, Any]:
    res = requests.get(f"{BACKEND_URL}/metrics", timeout=REQUEST_TIMEOUT)
    res.raise_for_status()
    return res.json()


@st.cache_data(ttl=300, show_spinner=False)
def api_plot_bytes(path: str) -> bytes:
    res = requests.get(f"{BACKEND_URL}{path}", timeout=REQUEST_TIMEOUT)
    res.raise_for_status()
    return res.content


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 860px;
        }
        .dr-header {
            margin-bottom: 1.25rem;
        }
        .dr-eyebrow {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #2563EB;
            margin-bottom: 0.25rem;
        }
        .dr-title {
            font-size: 2.15rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
            margin: 0 0 0.45rem 0;
        }
        .dr-subtitle {
            font-size: 1rem;
            color: #475569;
            margin: 0;
        }
        .dr-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .dr-badge {
            display: inline-block;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 1rem;
            letter-spacing: 0.01em;
        }
        .dr-conf {
            font-size: 0.9rem;
            color: #475569;
            margin-left: 0.65rem;
            font-weight: 600;
        }
        .dr-prob-row {
            margin-top: 0.65rem;
        }
        .dr-prob-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            color: #334155;
            margin-bottom: 0.22rem;
            font-weight: 500;
        }
        .dr-prob-track {
            width: 100%;
            height: 9px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }
        .dr-prob-fill {
            height: 100%;
            border-radius: 999px;
        }
        .dr-term-chip {
            display: inline-block;
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
            color: #1E293B;
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
            font-size: 0.82rem;
            margin: 0.2rem 0.3rem 0.2rem 0;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }
        .dr-error-card {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
            font-size: 0.92rem;
            color: #1E293B;
        }
        .dr-kpi {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            text-align: center;
        }
        .dr-kpi-val {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .dr-kpi-lbl {
            font-size: 0.78rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-top: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(result: dict[str, Any]) -> None:
    topic = result["topic"]
    conf = result["confidence"]
    colors = TOPIC_COLORS[topic]

    st.markdown(
        f"""
        <div class="dr-card">
            <div style="display:flex; align-items:center; flex-wrap:wrap; margin-bottom:0.35rem;">
                <span class="dr-badge" style="color:{colors['fg']}; background:{colors['bg']};">
                    {topic}
                </span>
                <span class="dr-conf">Confidence: {conf:.1%}</span>
            </div>
            <div style="font-size:0.86rem; color:#64748B; margin-bottom:0.85rem;">
                {colors['desc']}
            </div>
        """,
        unsafe_allow_html=True,
    )

    for label in TOPIC_ORDER:
        prob = result["probabilities"][label]
        bar_color = TOPIC_COLORS[label]["bar"]
        st.markdown(
            f"""
            <div class="dr-prob-row">
                <div class="dr-prob-label">
                    <span>{label}</span>
                    <span>{prob:.1%}</span>
                </div>
                <div class="dr-prob-track">
                    <div class="dr-prob-fill" style="width:{max(prob * 100, 1.0):.1f}%; background:{bar_color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    terms = result.get("top_terms", [])
    if terms:
        chips = "".join(
            f'<span class="dr-term-chip">{item["term"]} (+{item["weight"]:.2f})</span>'
            for item in terms
        )
        st.markdown(
            f"""
            <div style="margin-top:1rem; font-size:0.82rem; color:#64748B; font-weight:600;">
                Top contributing n-grams
            </div>
            <div style="margin-top:0.25rem;">{chips}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("</div>", unsafe_allow_html=True)

    if not result.get("known_vocabulary_match", True):
        st.warning(
            "None of the words matched strong positive features from the training set. "
            "Treat this prediction as low-reliability and review manually."
        )
    elif conf < 0.50:
        st.info(
            "Low confidence (< 50%): this doubt may span multiple topics or fall outside "
            "the 3 course categories."
        )


def main() -> None:
    inject_styles()

    st.markdown(
        """
        <div class="dr-header">
            <div class="dr-eyebrow">A4 · AI/ML Developer · TF-IDF + Logistic Regression</div>
            <h1 class="dr-title">Doubt Router</h1>
            <p class="dr-subtitle">
                Classify a student's question into <strong>Python basics</strong>,
                <strong>DSA</strong>, or <strong>Aptitude</strong> with confidence scores and keyword attribution.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    backend_online = api_health()
    if not backend_online:
        st.error(
            f"Cannot reach the FastAPI backend at `{BACKEND_URL}`. "
            "Start it with `uvicorn app.main:app --port 8000` inside `backend/` "
            "or set the `BACKEND_URL` environment variable."
        )
        return

    metrics = api_metrics()

    tab_router, tab_eval, tab_batch, tab_api = st.tabs(
        ["Route a Doubt", "Model Evaluation", "Batch Routing", "API Reference"]
    )

    with tab_router:
        if "question_input" not in st.session_state:
            st.session_state["question_input"] = ""

        st.markdown("##### Quick examples")
        cols = st.columns(3)
        for idx, (sample_q, tag) in enumerate(EXAMPLE_QUESTIONS):
            with cols[idx % 3]:
                short_label = sample_q if len(sample_q) <= 44 else sample_q[:41] + "..."
                if st.button(short_label, key=f"ex_{idx}", use_container_width=True, help=f"[{tag}] {sample_q}"):
                    st.session_state["question_input"] = sample_q

        question = st.text_area(
            "Enter a student's question",
            key="question_input",
            height=110,
            placeholder="e.g. How do I reverse a linked list iteratively in O(1) space?",
        )

        col_btn, col_note = st.columns([1, 3])
        with col_btn:
            submitted = st.button("Route Doubt", type="primary", use_container_width=True)
        with col_note:
            st.caption(
                f"Backend: `{BACKEND_URL}` · Trained on {metrics['dataset_size']} labelled questions "
                f"({metrics['train_size']} train / {metrics['test_size']} test)."
            )

        if submitted or question.strip():
            if not question.strip():
                st.error("Please enter a student question before routing.")
            else:
                try:
                    result = api_route(question)
                    render_prediction_card(result)
                except (requests.RequestException, RuntimeError) as exc:
                    st.error(str(exc))

    with tab_eval:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f'<div class="dr-kpi"><div class="dr-kpi-val">{metrics["test_accuracy"]:.1%}</div>'
                f'<div class="dr-kpi-lbl">Test Accuracy</div></div>',
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f'<div class="dr-kpi"><div class="dr-kpi-val">{metrics["test_macro_f1"]:.3f}</div>'
                f'<div class="dr-kpi-lbl">Macro F1</div></div>',
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f'<div class="dr-kpi"><div class="dr-kpi-val">{metrics["cv_5fold_mean"]:.1%}</div>'
                f'<div class="dr-kpi-lbl">5-Fold CV Mean</div></div>',
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f'<div class="dr-kpi"><div class="dr-kpi-val">{metrics["dataset_size"]}</div>'
                f'<div class="dr-kpi-lbl">Dataset Size</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        c_left, c_right = st.columns([1.05, 1.0])
        with c_left:
            st.subheader("Confusion Matrix")
            st.image(api_plot_bytes("/metrics/confusion-matrix"), use_container_width=True)
        with c_right:
            st.subheader("Model Comparison")
            st.image(api_plot_bytes("/metrics/model-comparison"), use_container_width=True)

        st.subheader("Comparison Table")
        comp_df = pd.DataFrame(metrics["model_comparison"])[
            ["model", "test_accuracy", "test_macro_f1", "cv_mean", "cv_std"]
        ]
        comp_df.columns = ["Model", "Test Accuracy", "Test Macro F1", "5-Fold CV Mean", "CV Std"]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.subheader(f"Misclassified Held-Out Examples ({metrics['misclassified_count']})")
        errors = metrics.get("misclassified_examples", [])
        if not errors:
            st.success("Zero errors on this held-out split.")
        else:
            for err in errors:
                probs = ", ".join(f"{k}: {v:.1%}" for k, v in err["probabilities"].items())
                terms = ", ".join(
                    f"<code>{t['term']}</code> (+{t['contribution']:.2f})"
                    for t in err.get("top_predicted_terms", [])
                )
                terms_html = (
                    f'<br/><span style="font-size:0.82rem; color:#475569;">'
                    f'Pushed toward {err["predicted_topic"]} by: {terms}</span>'
                    if terms
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="dr-error-card">
                        <strong>ID #{err['id']}:</strong> {err['question']}<br/>
                        <span style="color:#0F766E;"><strong>True:</strong> {err['true_topic']}</span>
                        &nbsp;·&nbsp;
                        <span style="color:#B45309;"><strong>Predicted:</strong> {err['predicted_topic']}</span><br/>
                        <span style="font-size:0.82rem; color:#475569;">{probs}</span>{terms_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.caption(
            "Honest caveat: with only 30 held-out test samples (10 per topic), each error changes "
            "accuracy by 3.3 percentage points. The 5-fold CV score gives a lower-variance estimate."
        )

    with tab_batch:
        st.write("Paste multiple questions (one per line) or upload a CSV containing a `question` column.")
        pasted = st.text_area(
            "One question per line",
            height=130,
            placeholder=(
                "How do I catch a ValueError in Python?\n"
                "What is the time complexity of merge sort?\n"
                "Find the compound interest on Rs 5000 at 10% for 2 years."
            ),
        )
        uploaded = st.file_uploader("Or upload CSV", type=["csv"])

        if st.button("Route Batch", type="primary"):
            questions: list[str] = []
            if uploaded is not None:
                batch_df = pd.read_csv(uploaded)
                if "question" not in batch_df.columns:
                    st.error("Uploaded CSV must contain a `question` column.")
                    st.stop()
                questions = [str(q).strip() for q in batch_df["question"].dropna() if str(q).strip()]
            else:
                questions = [line.strip() for line in pasted.splitlines() if line.strip()]

            if not questions:
                st.warning("Add at least one question to route.")
            else:
                try:
                    results = api_route_batch(questions)
                    out_df = pd.DataFrame(
                        [
                            {
                                "question": item["question"],
                                "predicted_topic": item["topic"],
                                "confidence": f"{item['confidence']:.1%}",
                            }
                            for item in results
                        ]
                    )
                    st.dataframe(out_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download routed CSV",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="routed_doubts.csv",
                        mime="text/csv",
                    )
                except (requests.RequestException, RuntimeError) as exc:
                    st.error(str(exc))

    with tab_api:
        st.write("Call the FastAPI backend via HTTP:")
        st.code(
            f"""curl -X POST "{BACKEND_URL}/route" \\
  -H "Content-Type: application/json" \\
  -d '{{"question": "How does binary search achieve O(log n) time?"}}'""",
            language="bash",
        )
        st.write("Or call the Python function directly inside `backend/`:")
        st.code(
            """from src.router import route, route_with_details

topic = route("How does binary search achieve O(log n) time?")
print(topic)  # -> "DSA"

details = route_with_details("Why does 0.1 + 0.2 not equal 0.3 in Python?")
print(details["topic"], details["confidence"], details["probabilities"])""",
            language="python",
        )
        st.markdown(f"Interactive OpenAPI docs: [{BACKEND_URL}/docs]({BACKEND_URL}/docs)")


if __name__ == "__main__":
    main()
