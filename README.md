<p align="center">
  <img src="app/static/images/serene-logo.svg" alt="Serene logo" width="68" height="68" />
</p>

<h1 align="center">Mental Health Analyser | Serene</h1>

<p align="center">
  A calm, privacy-first, AI-powered mental wellness web application built with <strong>Flask</strong>, <strong>scikit-learn</strong>, <strong>SQLite</strong>, and a monochromatic <strong>Sage Green</strong> ChatGPT-inspired interface.
</p>

---

> **Important Disclaimer:** Serene is an educational wellness and reflection tool. **It does not provide medical diagnoses, clinical risk assessments, or therapy, and AI responses may be incorrect.** If you are in immediate danger or crisis, contact local emergency services or a qualified professional:
> - **India:** Emergency **112** · Tele-MANAS **14416**
> - **US / Canada:** **988** Suicide & Crisis Lifeline
> - **UK:** **111** (NHS) · **116 123** (Samaritans)
> *(Verify helpline availability for your region before deploying.)*

---

## Features

### 1. Chat Assistant (`/`)
- Clean, calm ChatGPT-inspired layout with a collapsible Pale Sage sidebar, live conversation search, and **Light (Sage Mist)** / **Dark (Deep Sage)** themes.
- Empathetic, context-aware conversations with SSE **streaming responses**, **Stop generation**, **Copy**, **Regenerate**, **Clear**, and Markdown rendering.
- Automatic **safety screening** with immediate helpline guidance and suppressed numeric scoring for crisis language.
- Optional **local LLM integration** (e.g., Ollama / llama.cpp OpenAI-compatible server on `localhost` / `127.0.0.1`) with automatic fallback to the built-in hybrid engine when offline.

### 2. Emotional Wellness Analyzer (`/analyzer`)
- Dual-branch analysis combining emotion probability breakdown (**Sadness, Fear, Anger, Joy, Neutral** summing to `100%`) with distress indicators and qualitative self-care suggestions.
- Handles negation, sarcasm contrast, ambiguous phrasing, and Hindi/Hinglish cues; uses `j-hartmann/emotion-english-distilroberta-base` automatically if cached locally or `ENABLE_HF_DOWNLOAD=1`, falling back smoothly to the fast offline hybrid engine.
- Suppresses numeric scores on crisis input and supports optional `"Attach to chat"` reflection context and `save_text=False` privacy redaction.

### 3. Personal Dashboard (`/dashboard`), Mood Tracker (`/mood`), Journal (`/journal`), & Reports (`/reports`)
- **Personal Dashboard:** Today's check-in, weekly self-care tracking, recent conversations, and qualitative non-averaging trend statements (never labels a user with a crude average depression percentage).
- **Mood Tracker:** Daily mood selection, optional note, interactive month calendar overview shaded in sage tones, 7-day / 30-day trend bars, and history list.
- **Journal:** Create, edit, delete, mood-tag, and live-search private journal entries.
- **Reports & ML Benchmarks:** Filterable saved analysis reports (`/reports`) plus full dataset and model evaluation dashboard (`/models`).

### 4. Three-Tier Personalized AI Memory (`/memory`)
- **Short-term:** Recent messages in the active conversation.
- **Conversation Memory (Review-Gated):** Summaries of past chats are saved as `pending_review` and are **never** injected into future AI prompts unless explicitly approved by the user. Users can approve, edit, or delete memories at any time.
- **User Preferences:** Communication personality, theme, default classifier, and optional personal context.

### 5. DASS-21 Clinical Check-in (`/dass`)
- 21-item reflection questionnaire scored using models trained with a **zero-leakage split** (first 21 items predict the unseen second half of DASS-42).

### 6. Authentication, Privacy & Security (`/login`, `/signup`, `/account`, `/privacy`)
- Salted password hashing (`werkzeug.security`), password strength validation, **Remember Me**, and configurable session idle expiration.
- Full user-record isolation across all 10 SQLite tables (`PRAGMA foreign_keys = ON`, `WAL` mode, cascading account deletion).
- **Security controls:** CSRF protection (token + `Origin` check), strict Content Security Policy (`script-src 'self'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store` on personal/auth routes, SSRF allowlist on LLM endpoint URLs (validated both on save and before calling), sliding-window rate limiting with stale-bucket pruning, privacy log redaction, and fail-fast `SECRET_KEY` check in production.

---

## Design System — Monochromatic Sage Green

| Token | Hex | Usage |
|---|---|---|
| Deep Forest Sage | `#253D32` | Headings, logo badge, strong contrast |
| Dark Sage | `#496B57` | Primary buttons, active states |
| Muted Sage | `#789A83` | Accents, icons, chart highlights |
| Soft Sage | `#B5CCBA` | User chat bubbles, soft highlights |
| Pale Sage | `#DCE8DF` | Sidebar, secondary panels |
| Sage Mist | `#F5F8F5` | Main background (default light theme) |

---

## Datasets & ML Benchmarks

Models are trained via `python3 train_models.py` (**~6.3 seconds** on CPU; binary `.joblib` files are ignored in Git and regenerated cleanly from the included public datasets).

1. **DASS-42 (OpenPsychometrics, 2017–2019)** — `data/DASS_data_21.02.19/data.csv`
   - 39,775 raw respondents → **34,576 valid respondents** (removed invalid fake-word checks and ages outside 13–100).
   - **Zero-leakage evaluation** (predicting unseen items 22–42 from items 1–21):
     - Depression: Linear/Ridge Regression `R² = 0.8825` (`MAE = 3.235`); Random Forest Classifier `Acc = 0.6666`, `Macro F1 = 0.6117` (with `class_weight="balanced"`).
     - Anxiety & Stress metrics available in [`models/metrics.json`](models/metrics.json) and live on `/models`.
2. **DepSeverity (Reddit Depression Severity, WWW '22)** — `data/Reddit_depression_dataset.csv`
   - **3,549 cleaned posts** across `minimum`, `mild`, `moderate`, and `severe`.
   - Random Forest Classifier: `Acc = 0.7225`, `Weighted F1 = 0.7139`, `Macro F1 = 0.4629`.

---

## Project Structure

```text
mental-health-project/
├── app/
│   ├── __init__.py              # Flask factory, CSRF, CSP, HSTS, privacy log filter, error handlers
│   ├── security.py              # CSRF helpers, bounded rate limiter, SSRF URL validator
│   ├── ai/                      # Analyzer, inference, prompts, safety guard, memory engine, LLM client
│   ├── database/                # SQLite 10-table schema, WAL, safe migrations & repositories
│   ├── routes/                  # main.py (HTML pages), auth.py (accounts), api.py (REST + SSE API)
│   ├── static/
│   │   ├── css/                 # theme.css (Sage Green tokens), styles.css (responsive UI)
│   │   ├── images/              # serene-logo.svg
│   │   └── js/                  # theme-init.js (CSP-safe), app.js
│   └── templates/               # base.html + main/, auth/, errors/
├── data/                        # Public DASS-42 & DepSeverity datasets
├── models/
│   └── metrics.json             # Tracked benchmark metrics (*.joblib generated locally)
├── tests/                       # test_app.py & test_phase9.py (unittest suite)
├── .env.example                 # Environment variable template
├── app.py                       # Entry point
├── config.py                    # Development / Testing / Production configs
├── train_models.py              # Reproducible ML training pipeline (~6s)
├── requirements.txt             # Full app dependencies (Flask, Argon2id, OAuth, ML, Transformers/Qwen3)
└── requirements-optional.txt    # Optional dataset pipelines, FAISS, Gunicorn & QA tools
```

---

## Getting Started (Local Setup)

### Prerequisites
- Python **3.10+** (tested on Python 3.13)
- `pip`

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/Jatinchandra9/Mental-Health-Analyser-Serene.git
cd Mental-Health-Analyser-Serene

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows (PowerShell)

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Train ML models locally (~6 seconds; generates models/*.joblib)
python3 train_models.py

# 5. Run the automated test suite (optional, recommended)
python3 -m unittest discover -s tests -v

# 6. Start the development server
export FLASK_ENV=development     # macOS / Linux
# $env:FLASK_ENV="development"   # Windows (PowerShell)
python3 app.py
```

Open **http://127.0.0.1:5050** in your browser.

### Optional: Enable Local LLM (Ollama)
1. Start Ollama locally (default: `http://localhost:11434`) and pull a model (e.g., `ollama pull llama3.2`).
2. In Serene, open **Settings / Profile → Preferences**, set the **Local LLM URL** to `http://localhost:11434`, and enter your model name.
3. If the local LLM is offline or unreachable, Serene automatically falls back to its built-in empathetic engine.

### Optional: Datasets, FAISS Vector Search & QA Tools
```bash
pip install -r requirements-optional.txt
ENABLE_HF_DOWNLOAD=1 FLASK_ENV=development python3 app.py
```

### Production Notes
1. Copy `.env.example` to `.env` and set a strong random `SECRET_KEY`:
   ```bash
   cp .env.example .env
   python3 -c "import secrets; print(secrets.token_hex(32))"
   ```
2. Set `FLASK_ENV=production`, `SESSION_COOKIE_SECURE=1`, and `ENABLE_HSTS=1` behind HTTPS.
3. Serve with a production WSGI server (e.g., `gunicorn -w 2 -b 0.0.0.0:5050 "app:app"`) and use PostgreSQL for multi-user deployments.
4. Never run `app.py` with `DEBUG=True` in production.

---

## Testing

Run the complete test suite covering authentication, CSRF, cross-user isolation, SSE streaming, safety/crisis suppression, AI failure fallback, emotion & context analysis, adaptive learning, mood/journal/dashboard, memory review gate, and production config checks:

```bash
python3 -m unittest discover -s tests -v
```

## Adaptive Live Learning (Safe & Privacy-Preserving)

Serene includes a separate learning module ([`app/ai/adaptive_learning.py`](app/ai/adaptive_learning.py)) wired into `_prepare_chat_pipeline()`, `api_chat_stream()`, `api_chat()`, and `POST /api/chat/feedback` in [`app/routes/api.py`](app/routes/api.py):
- **Never retrains base ML/LLM weights from live messages.** Instead, it updates per-user communication preferences (concise replies, step-by-step guidance, validation-first, gentle questions vs. lists) and de-identified aggregate guidance.
- **Safety:** Crisis and self-harm messages are strictly excluded from learning logs and preference updates, and learned rules never override safety responses or non-clinical notices.
- **Privacy Controls:** Users can view learned rules, toggle learning on/off, or reset & delete all learning data on `/memory` (`GET/DELETE /api/learning`, `PUT /api/learning/toggle`).
- **Nightly Aggregate Job (cron):**
  ```bash
  0 2 * * * cd /path/to/Mental-Health-Analyser-Serene && flask --app app run-learning-job
  ```
