# VeriScope — Real-Time, Explainable Misinformation Analysis System

![CI](https://github.com/Sejalsoni30/VeriScope/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-ff4b4b)
![License](https://img.shields.io/badge/License-MIT-green)

> **Disclaimer:** VeriScope is an **assistive research tool**, not a final fact-checker or arbiter of truth. It explicitly outputs **`UNCERTAIN`** when confidence is low and may still make mistakes on satire, opinion, or breaking news. Always verify claims against primary sources and independent fact-checks.

---

## Architecture

```mermaid
flowchart LR
    U[User: Text or URL] --> ST[Streamlit UI]
    RSS[Live RSS Feeds: BBC / The Hindu / NDTV / Reuters] --> FM[RSS Feed Monitor]
    ST --> API[FastAPI Backend]
    API --> UE[Safe URL Extractor: trafilatura + SSRF Guard]
    API --> CL[Leakage-Free Cleaner + Lang Detector]
    CL --> ML{Model Router}
    ML -->|English| EN[DistilBERT / TF-IDF Baseline]
    ML -->|Hindi / Hinglish| HI[XLM-RoBERTa]
    EN --> CAL[UNCERTAIN Threshold + LIME/SHAP]
    HI --> CAL
    API --> FC[Google Fact Check Tools API]
    API --> DB[(SQLite: Predictions, Feedback, RSS)]
    FM --> ML
    FM --> DB
```

---

## Key Features
- **Text or URL Analysis:** Auto-extracts article bodies safely with `trafilatura` (blocks localhost/private IPs against SSRF).
- **Calibrated Abstention:** Returns **`REAL`**, **`FAKE`**, or **`UNCERTAIN`** instead of forcing low-confidence verdicts.
- **Explainability:** Highlights influential words pushing toward `FAKE` (red) or `REAL` (green) via LIME, SHAP, or fast linear TF-IDF attribution.
- **External Fact-Checking:** Cross-checks claims against the **Google Fact Check Tools API** and links matching reviews.
- **Live RSS Monitoring:** Continuously scores headlines from BBC World, The Hindu, NDTV, and Reuters with SQLite logging and dashboard filtering.
- **Multilingual Support:** Routes Devanagari Hindi and Romanized Hinglish to **XLM-RoBERTa**.
- **Feedback Loop:** Logs predictions and 👍/👎 feedback in SQLite for future auditing and retraining.
- **Free Deployment Ready:** Containerized with Docker, `docker-compose`, GitHub Actions CI, and Hugging Face Spaces (`7860`).

---

## Results Summary (RQ1–RQ2)

> Populate after running Steps 3–6 on Google Colab (`python -m veriscope.evaluate`). No placeholder numbers are fabricated here.

| Model | ISOT Macro F1 | ISOT ROC-AUC | ISOT ECE | LIAR Macro F1 | Drop (ISOT→LIAR) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | *Run `baselines.py`* | — | — | — | — |
| TF-IDF + Linear SVM | *Run `baselines.py`* | — | — | — | — |
| TF-IDF + Multinomial NB | *Run `baselines.py`* | — | — | — | — |
| BiLSTM (GloVe) | *Run `bilstm.py`* | — | — | — | — |
| DistilBERT (`en`) | *Run Step 5 notebook* | — | — | — | — |
| XLM-RoBERTa (`hi/hinglish`) | *Run Step 9 notebook* | — | — | — | — |

---

## Quick Start (Local)

```bash
git clone https://github.com/Sejalsoni30/VeriScope.git
cd VeriScope
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

### Run Backend + Frontend
```bash
# Terminal 1 — FastAPI backend
uvicorn api.main:app --reload --port 8000

# Terminal 2 — Streamlit UI
streamlit run app/streamlit_app.py
```

### Run with Docker Compose
```bash
docker compose -f docker/docker-compose.yml up --build
```

### Deploy Free on Hugging Face Spaces
1. Create a **Docker** Space on Hugging Face.
2. Copy `docker/Dockerfile.hf` to the Space root as `Dockerfile`.
3. Add optional Secrets in Space Settings: `GOOGLE_FACTCHECK_API_KEY`, `HF_MODEL_REPO_EN`, `HF_MODEL_REPO_MULTI` (never commit tokens!).
4. Push — the container launches FastAPI on `127.0.0.1:8000` and Streamlit on `0.0.0.0:7860`.

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service status, loaded model backends, uncertainty threshold |
| `POST` | `/predict` | Classify pasted text, return verdict, confidence, highlights, fact-checks |
| `POST` | `/predict_url` | Safely extract article URL and classify |
| `GET` | `/feed` | Retrieve scored RSS headlines (`?label=FAKE&limit=30`) |
| `POST` | `/feed/refresh` | Trigger an immediate live RSS scoring cycle |
| `POST` | `/feedback` | Log user feedback (`prediction_id`, `is_correct`) |
| `GET` | `/metrics/summary` | Aggregate runtime prediction, feedback, and RSS statistics |

Interactive docs are available at `http://localhost:8000/docs`.

---

## Screenshots / Demo
*Add screenshots or a demo GIF under `reports/figures/` after starting the Streamlit app.*

## Limitations & Ethics
- Benchmark bias (ISOT represents 2016–2017 US political news; style ≠ truth).
- Satire, parody, and opinion pieces may trigger false positives.
- Never use automated verdicts for silent censorship without human review.
- See [reports/research_report.md](reports/research_report.md) for full RQ1–RQ5 methodology and ethics analysis.

## Running Tests & Lint
```bash
ruff check src api app tests
pytest -v
```

## License
MIT — see [LICENSE](LICENSE).
