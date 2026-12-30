# Doubt Router — Student Question Classifier (A4 · AI/ML Developer)

A full-stack **doubt router** with cleanly separated **`backend/`** (FastAPI + scikit-learn ML service) and **`frontend/`** (Streamlit web UI). It reads a student's question and classifies it into one of three course topics:

- **`Python basics`** — syntax, built-in types, exceptions, file I/O, scope, OOP
- **`DSA`** — time/space complexity, arrays, linked lists, trees, graphs, greedy, DP
- **`Aptitude`** — quantitative word problems, probability, permutations, series, logic, ratios

---

## Project Structure

```text
.
├── backend/                          # FastAPI API + ML pipeline, data, notebook, tests
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py                   # REST API (/health, /route, /route/batch, /metrics)
│   ├── data/
│   │   └── doubts.csv                # 120 balanced student questions (40 per topic)
│   ├── models/
│   │   ├── doubt_router.joblib       # Trained TF-IDF + Logistic Regression pipeline
│   │   └── evaluation_metrics.json   # Metrics, CV scores, confusion matrix, errors
│   ├── notebooks/
│   │   └── doubt_router.ipynb        # Executed Jupyter / Colab notebook + embeddings bonus
│   ├── outputs/
│   │   ├── confusion_matrix.png      # Held-out test confusion matrix
│   │   └── model_comparison.png      # Model comparison chart (test vs 5-fold CV)
│   ├── src/
│   │   ├── __init__.py
│   │   ├── train.py                  # Training, 5-fold CV, plots, metrics export
│   │   └── router.py                 # Deliverable route(question) -> topic (+ CLI)
│   ├── tests/
│   │   └── test_router.py            # Dataset, route(), and FastAPI TestClient tests
│   ├── .python-version               # 3.11.11 for Render builds
│   └── requirements.txt              # Backend-only dependencies
│
├── frontend/                         # Frontend apps calling the backend REST API
│   ├── dist/                         # Static web app for Render Static Site (zero cold-start)
│   │   ├── index.html
│   │   ├── styles.css
│   │   ├── app.js
│   │   └── config.js                 # Default backend API URL (also editable in the UI)
│   ├── .streamlit/
│   │   └── config.toml               # Headless server & theme configuration
│   ├── .python-version               # 3.11.11 for Render builds
│   ├── app.py                        # One-page Streamlit demo (single, batch, eval, API)
│   └── requirements.txt              # Frontend-only dependencies (streamlit, requests, pandas)
│
├── render.yaml                       # Multi-service Render Blueprint (backend + frontend)
├── .gitignore
└── README.md
```

---

## Deliverables Checklist

| # | Deliverable | Location |
|---|---|---|
| 1 | Labelled CSV dataset (120 questions, 40 per topic) | [`backend/data/doubts.csv`](backend/data/doubts.csv) |
| 2 | Executed Jupyter / Google Colab notebook (with optional embeddings bonus) | [`backend/notebooks/doubt_router.ipynb`](backend/notebooks/doubt_router.ipynb) |
| 3 | Accuracy, confusion matrix, and real misclassified examples + why | [`backend/outputs/confusion_matrix.png`](backend/outputs/confusion_matrix.png), [`backend/models/evaluation_metrics.json`](backend/models/evaluation_metrics.json) |
| 4 | Callable `route(question) -> topic` function | [`backend/src/router.py`](backend/src/router.py) |
| 5 | One-page Streamlit demo + FastAPI REST backend | [`frontend/app.py`](frontend/app.py), [`backend/app/main.py`](backend/app/main.py) |
| 6 | Documentation + Render two-service Blueprint | [`README.md`](README.md), [`render.yaml`](render.yaml) |

---

## Results & Honest Evaluation

Evaluated with a **stratified 75/25 train/test split** (`90 train / 30 test`, `10 test questions per topic`, `random_state=42`) plus **5-fold stratified cross-validation** across all 120 examples.

### Model Comparison

| Model | Test Accuracy | Test Macro F1 | 5-Fold CV Mean | CV Std |
|---|---:|---:|---:|---:|
| **TF-IDF (word 1–2) + LogReg** *(primary)* | **76.7%** (`23/30`) | **0.762** | **80.0%** | ± 1.7% |
| TF-IDF (word 1–2) + MultinomialNB | 76.7% | 0.762 | 79.2% | ± 6.5% |
| TF-IDF (word + char_wb 3–5) + LogReg | 93.3% | 0.933 | 84.2% | ± 3.1% |

> **Honest caveat:** With only 30 held-out test samples, a single error shifts accuracy by **3.3 percentage points**. The 5-fold CV score gives a lower-variance estimate.

![Confusion Matrix](backend/outputs/confusion_matrix.png)

![Model Comparison](backend/outputs/model_comparison.png)

### 3 Examples the Model Gets Wrong (and Why)

1. **ID #8 (`Python basics` → `Aptitude`, 43.9%):** *"Why do I get a KeyError when accessing a dictionary key that is missing?"*  
   `keyerror` never appeared in training, while `"missing"` appeared in Aptitude (*"Find the missing term in the sequence"*).
2. **ID #119 (`Aptitude` → `Python basics`, 35.2%):** *"What is the maximum number of elements in the intersection of a set of size 5 and a set of size 8?"*  
   Polysemy on `"set"` and `"elements"` caused a near 3-way tie (`35.2% / 32.5% / 32.3%`).
3. **ID #54 (`DSA` → `Python basics`, 46.5%):** *"How does merge sort guarantee O(n log n) time in all cases and why does it need O(n) space?"*  
   scikit-learn's built-in `ENGLISH_STOP_WORDS` does not remove `"does"`, `"use"`, or `"using"`, and the default tokenizer drops 1-letter tokens (`O`, `n`). Adding `char_wb` (3–5) n-grams recovers part of that signal (+4.2 pts CV).

---

## How to Run Locally

### 1. Start the Backend (`http://127.0.0.1:8000`)

```bash
cd backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements.txt
python -m src.train                  # optional: retrain & regenerate plots/metrics
uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### 2. Start the Frontend (`http://127.0.0.1:8501`)

Open a second terminal:

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py --server.port 8501
```

If your backend runs on a different URL, set `BACKEND_URL`:

```powershell
$env:BACKEND_URL = "http://127.0.0.1:8000"
streamlit run app.py --server.port 8501
```

### 3. Call `route(question) -> topic` Directly

```bash
cd backend
python -m src.router "A boat travels 24 km downstream in 2 hours. Find stream speed."
```

```python
from src.router import route
print(route("How does binary search achieve O(log n) time?"))  # -> "DSA"
```

### 4. Run Backend + API Tests

```bash
cd backend
pip install pytest httpx
python -m pytest -v
```

### 5. REST API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
| `POST` | `/route` | Classify one question (`{"question": "..."}`) |
| `POST` | `/route/batch` | Classify up to 200 questions (`{"questions": ["..."]}`) |
| `GET` | `/metrics` | Held-out metrics, CV scores, comparison table, errors |
| `GET` | `/metrics/confusion-matrix` | PNG confusion matrix |
| `GET` | `/metrics/model-comparison` | PNG model comparison chart |

---

## Deploy on Render (`backend` + `frontend`)

This repo includes a two-service Blueprint at [`render.yaml`](render.yaml):

1. Push this repository to **GitHub**.
2. On [render.com](https://render.com/), click **New → Blueprint** and select your repo.
3. Render creates two independent free-tier web services:
   - **`doubt-router-backend`** (`rootDir: backend`)
     - Build: `pip install --upgrade pip && pip install -r requirements.txt && python -m src.train`
     - Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
     - Health check: `/health`
   - **`doubt-router-frontend`** (`type: web`, `runtime: static`, `rootDir: frontend`, `staticPublishPath: dist`)
     - Build Command: *(empty — `frontend/dist/` is already built and committed; existing `pip install ...` also passes)*
     - Publish Directory: `dist`
     - Default backend URL is configured in [`frontend/dist/config.js`](frontend/dist/config.js) (`https://doubt-router-backend.onrender.com`), and can also be switched live from the **API status pill** in the header or via `?backend=https://<your-backend>.onrender.com`.
     - *(If you prefer deploying the Streamlit demo [`frontend/app.py`](frontend/app.py) instead, create a **Python 3 Web Service** with `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`.)*

---

## What I Would Improve Next

1. **Grow the dataset (500+ real student doubts):** Add anonymized real doubts including typos, informal phrasing, code snippets, and tricky boundary cases.
2. **Fix domain stop-words & tokenization:** Filter framing words (`does`, `use`, `using`) and keep code/math tokens (`O(n)`, `n^2`, `//`, `**`, `%`).
3. **Promote `word + char_wb` or quantized embeddings:** Use `TF-IDF (word + char_wb 3–5)` (+4.2 pts CV) or ONNX-quantized `all-MiniLM-L6-v2` to fix polysemy without heavy PyTorch RAM overhead.
4. **Abstention & TA feedback loop:** Route low-confidence queries (`< 0.45`) to "Needs Triage" and log TA corrections to retrain periodically.
5. **Lock down CORS in production:** Set `ALLOWED_ORIGINS` on `doubt-router-backend` to the exact deployed frontend origin instead of `*`.
