# Serene — User Guide

> **A quiet space to understand your mind.**  
> *Mental Health Analyser | Serene* is a privacy-first AI emotional wellness companion designed to help you reflect on everyday emotions, track moods, journal privately, and access immediate crisis support when needed.

> **Important Note:** Serene is an educational and reflective wellness tool. **It does not provide medical diagnoses, prescribe medication, or replace a licensed therapist, doctor, or emergency service.** AI responses may occasionally be inaccurate.
> - **India Emergency:** **112**
> - **Tele-MANAS (India, free & 24/7):** **14416** (or **1-800-891-4416**)
> - **US / Canada:** **988** (Crisis Lifeline) · **911** (Emergency)
> - **UK:** **111** (NHS Mental Health) · **116 123** (Samaritans) · **999** (Emergency)

---

## 1. Getting Started

### Opening Serene
1. Open the app in your browser (locally at **http://127.0.0.1:5050**).
2. You will first see the **Home Page** introducing how Serene works (*Reflect → Understand → Talk it out*).
3. Click **Sign in** or **Begin your check-in** to open the Sign In page.
4. New here? Click **Create an account**:
   - Enter your **Full Name**, **Email**, and a strong **Password** (8+ characters, with at least one letter and one number).
   - Optionally check **Keep me signed in (Remember me)** on trusted devices.
5. Once signed in, you are taken straight to the **Chat Workspace** (`/chat`).

> **Security Tip:** If you do not check *Remember me*, sessions expire automatically after **60 minutes** of inactivity. Accessing `/chat` or `/account` while logged out redirects you safely to Sign In.

---

## 2. Using the Chat Assistant (`/chat`)

The Chat page feels like a calm, private conversation space:
- **Start talking:** Type whatever is on your mind or tap one of the four gentle prompt cards (*"I'm feeling stressed"*, *"I want to understand my emotions"*, *"I need help organizing my thoughts"*, *"I want to reflect on my day"*).
- **Keyboard shortcuts:** Press **Enter** to send · **Shift + Enter** for a new line.
- **Controls while chatting:**
  - **Stop button:** Pause a streaming reply anytime.
  - **Copy:** Copy Serene's response.
  - **Regenerate:** Ask for another wording of the last reply.
  - **Thumbs Up / Thumbs Down:** Rate helpfulness so Serene adapts to your preferred reply style over time (signed-in users, non-crisis chats only).
  - **Clear / New Chat / Rename / Delete:** Manage conversations from the top bar or left sidebar.
  - **Search conversations:** Filter your chat history live in the sidebar.
- **Theme toggle:** Click the moon/sun icon or **Profile → Quick preferences** to switch between **Light (Sage Mist)** and **Dark (Deep Sage)**.

### Understanding the Emotional Check-In Card
Below each normal AI reply, Serene shows a simple, compact card with **three things only** (no confusing ML jargon or percentages):
1. **Emotion:** The main feeling or combination of feelings noticed (e.g., *Anxiety*, *Stress and Frustration*, *Happiness*, *Mixed emotions*, or *Unclear* if the message is short/ambiguous).
2. **Intensity:** Strictly one of three simple levels — **Low**, **Moderate**, or **High** — reflecting the wording of that single message (not a clinical severity score).
3. **Suggestion:** One short, practical, gentle suggestion tailored to what you shared.

You can hide or show this card anytime under **Profile → Quick preferences → Show Emotional Check-In**.

### Mental Well-Being Questions
You can also ask general educational questions such as:
- *"What is emotional burnout?"*
- *"Why do people overthink?"*
- *"What is emotional regulation?"*
- *"When should someone seek professional support?"*

Serene answers in clear, everyday language without diagnosing you.

---

## 3. Crisis & Self-Harm Support

Your safety always comes first. Before showing any normal emotion card, Serene checks for signs of suicidal thoughts, self-harm, threats to hurt another person, abuse, or immediate danger (including indirect wording, common slang/typos, and Hindi-English phrases).

When serious danger is detected:
- **No normal emotion card or ordinary tip is shown.**
- A clear, high-contrast **You Don't Have to Face This Alone** card appears immediately with clickable phone links:
  - **Tele-MANAS: `14416`** (free, confidential, 24/7 support in India)
  - **Emergency: `112`** (immediate danger or medical emergency)
- If a message suggests someone has already harmed themselves or is about to act, Serene immediately prioritizes **Emergency `112`** and going to the nearest hospital.
- Harmless everyday mentions (e.g., *"I killed it at my presentation"* or *"writing a school assignment on suicide prevention"*) do **not** trigger crisis mode.
- **Privacy safeguard:** Crisis messages are **never** scored numerically and **never** used for adaptive learning.

---

## 4. Exploring Other Pages

| Page | Path | What You Can Do |
|---|---|---|
| **Personal Dashboard** | `/dashboard` | View today's mood check-in, weekly self-care progress, recent conversations, and qualitative trend summaries (*never reduces your mental health to a single average number*). |
| **Emotional Wellness Analyzer** | `/analyzer` | Paste a reflection or journal excerpt to see emotion signals, stress cues, positive markers, self-care ideas, and cross-day comparison. Check **Don't save raw text** for extra privacy, or click **Discuss this analysis in Chat →**. |
| **Mood Tracker** | `/mood` | Log daily moods with optional notes, browse the sage-shaded month calendar, and switch between 7-day and 30-day trends. |
| **Journal** | `/journal` | Write, edit, delete, mood-tag, and live-search private notebook entries. |
| **Reports & Benchmarks** | `/reports` | Filter and manage saved check-in and analysis reports. Open **View ML Benchmarks →** (`/models`) if you want to inspect the underlying dataset and model evaluation metrics. |
| **DASS-21 Check-in** | `/dass` | Complete the 21-item weekly reflection across mood, worry, and everyday stress (with demo presets for quick exploration). |
| **Memory & Learning** | `/memory` | Review AI-suggested conversation summaries before approving them, add/edit/delete approved memories, and manage what Serene has learned from your conversations. |
| **Account & Settings** | `/account` | Update your name/email, change your password, select your AI personality (*Empathetic Listener*, *Calm Wellness Coach*, *Structured Analyst*, *Gentle & Concise*), configure an optional local LLM, or permanently delete your account and all data. |
| **Help, Privacy & Safety** | `/privacy` | Read the full privacy notice, crisis helplines, and data controls. |

---

## 5. Personalized Memory & Adaptive Learning

Serene separates **Memory** and **Live Learning**, and gives you full control over both on `/memory`:

1. **Three-Tier Memory:**
   - *Short-term:* Last 10 turns inside the active chat.
   - *Conversation Memory:* Older chat summaries always start as **Pending Review** and are **never** used until you click **Approve**.
   - *Preference Memory:* Your chosen personality and optional personal context.
2. **Safe Live Adaptive Learning:**
   - Adjusts your reply style based on preferences you state (e.g., *"shorter answers"*, *"step by step"*, *"just listen before giving advice"*, *"prefer gentle questions over lists"*) and thumbs up/down feedback.
   - **Does NOT retrain base AI/ML models on your messages.**
   - **Never learns from crisis or self-harm messages.**
   - You can **view** active learned rules, **pause/resume learning** with one toggle, or click **Reset & Delete Learned Data** anytime.

---

## 6. Privacy & Account Controls

- All records (conversations, messages, mood logs, journals, analyses, memories, and learning logs) are strictly isolated to your signed-in account.
- Passwords are stored using salted cryptographic hashing.
- Personal pages send `Cache-Control: no-store` so pressing the browser Back button after logging out does not expose cached private pages.
- Deleting your account on `/account` requires password confirmation and **permanently deletes all associated data** across all database tables.

---

## 7. Quick Start (For Running Locally)

```bash
# 1. Clone the repository
git clone https://github.com/Jatinchandra9/Mental-Health-Analyser-Serene.git
cd Mental-Health-Analyser-Serene

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train ML models (~6 seconds; generates models/*.joblib)
python3 train_models.py

# 5. Start the server
export FLASK_ENV=development     # macOS / Linux
# $env:FLASK_ENV="development"   # Windows PowerShell
python3 app.py
```

Open **http://127.0.0.1:5050** in your browser.

### Optional Add-Ons
- **Local LLM (Ollama):** Run Ollama on `http://localhost:11434`, pull a model (e.g. `ollama pull llama3.2`), then configure the URL and model name inside **Settings / Account → Preferences**. Only `localhost` / `127.0.0.1` URLs (or hosts listed in `ALLOWED_LLM_HOSTS`) are accepted for security.
- **Nightly Aggregate Learning Job (de-identified, non-crisis only):**
  ```bash
  flask --app app run-learning-job
  ```
- **Run Automated Tests (45 checks):**
  ```bash
  python3 -m unittest discover -s tests -v
  ```

---

## 8. Troubleshooting

| Issue | Solution |
|---|---|
| `SECRET_KEY environment variable must be set` | For local testing, run `FLASK_ENV=development python3 app.py`. For production, copy `.env.example` to `.env` and set a strong `SECRET_KEY`. |
| Model files missing (`503` on analyze/chat) | Run `python3 train_models.py` (~6 seconds) to generate `models/dass_models.joblib` and `models/text_models.joblib`. |
| Port `5050` already in use | Stop the earlier process or set `FLASK_PORT=5051` before running `python3 app.py`. |
| Local Ollama says offline | Verify Ollama is running on `http://localhost:11434`; Serene automatically falls back to its built-in empathetic engine if unreachable. |
| Session expired unexpectedly | Sessions expire after 60 minutes of inactivity when *Remember me* is unchecked. Sign back in anytime. |
