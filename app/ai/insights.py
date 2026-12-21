"""Qualitative, non-clinical personal trend insights (no emotion score averaging)."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from typing import Any

from app.ai.analyzer import EMOTION_COLORS, EMOTION_ORDER

POSITIVE_MOODS = {"happy", "calm", "grateful", "hopeful", "relaxed", "good", "content"}
STEADY_MOODS = {"balanced", "okay", "neutral", "steady"}
STRAIN_MOODS = {"stressed", "anxious", "overwhelmed", "frustrated", "worried"}
LOW_MOODS = {"low", "sad", "tired", "exhausted", "lonely", "down"}

MOOD_CATEGORY = {}
for _m in POSITIVE_MOODS:
    MOOD_CATEGORY[_m] = "positive"
for _m in STEADY_MOODS:
    MOOD_CATEGORY[_m] = "steady"
for _m in STRAIN_MOODS:
    MOOD_CATEGORY[_m] = "strained"
for _m in LOW_MOODS:
    MOOD_CATEGORY[_m] = "low"


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        return None


def _dominant_from_emotions(emotions: dict[str, Any]) -> str | None:
    valid = {k: float(emotions[k]) for k in EMOTION_ORDER if k in emotions}
    if not valid:
        return None
    return max(valid, key=valid.get)


def _compute_streak(active_dates: set[date], today: date) -> int:
    streak = 0
    cursor = today
    if cursor not in active_dates and (today - timedelta(days=1)) in active_dates:
        cursor = today - timedelta(days=1)
    while cursor in active_dates:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def build_personal_dashboard_insights(
    *,
    mood_logs: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
    journal_entries: list[dict[str, Any]],
    self_care_logs: list[dict[str, Any]],
    today: date | None = None,
) -> dict[str, Any]:
    """
    Build qualitative trends, frequency counts, and gentle suggestions without
    averaging emotion probabilities into a clinical mental-health score.
    """
    today = today or date.today()
    this_week_start = today - timedelta(days=6)
    last_week_start = today - timedelta(days=13)
    last_week_end = today - timedelta(days=7)

    # --- Today's mood ---
    today_str = today.isoformat()
    today_mood = next((m for m in mood_logs if str(m.get("log_date", ""))[:10] == today_str), None)

    # --- Mood history (last 14 days) & week-over-week comparison ---
    moods_this_week = [m for m in mood_logs if (d := _parse_iso_date(m.get("log_date"))) and d >= this_week_start]
    moods_last_week = [
        m for m in mood_logs
        if (d := _parse_iso_date(m.get("log_date"))) and last_week_start <= d <= last_week_end
    ]

    def _count_stress_moods(items: list[dict[str, Any]]) -> int:
        return sum(1 for m in items if str(m.get("mood", "")).strip().lower() in STRAIN_MOODS)

    def _count_positive_moods(items: list[dict[str, Any]]) -> int:
        return sum(1 for m in items if str(m.get("mood", "")).strip().lower() in POSITIVE_MOODS)

    def _count_low_moods(items: list[dict[str, Any]]) -> int:
        return sum(1 for m in items if str(m.get("mood", "")).strip().lower() in LOW_MOODS)

    stress_this = _count_stress_moods(moods_this_week)
    stress_last = _count_stress_moods(moods_last_week)
    pos_this = _count_positive_moods(moods_this_week)
    low_this = _count_low_moods(moods_this_week)

    mood_timeline = []
    for m in mood_logs[:20]:
        mood_val = str(m.get("mood", "")).strip()
        mood_timeline.append({
            "id": m["id"],
            "date": str(m.get("log_date", ""))[:10],
            "mood": mood_val,
            "note": m.get("note", ""),
            "category": MOOD_CATEGORY.get(mood_val.lower(), "steady"),
        })

    # --- Emotion frequency counts (NOT averaged percentages!) ---
    emotion_analyses = [
        a for a in analyses
        if isinstance(a.get("emotions"), dict) and any(k in a["emotions"] for k in EMOTION_ORDER)
    ]

    analyses_this_week = [
        a for a in emotion_analyses if (d := _parse_iso_date(a.get("created_at"))) and d >= this_week_start
    ]
    analyses_last_week = [
        a for a in emotion_analyses
        if (d := _parse_iso_date(a.get("created_at"))) and last_week_start <= d <= last_week_end
    ]

    freq_all: Counter[str] = Counter()
    freq_this_week: Counter[str] = Counter()
    freq_last_week: Counter[str] = Counter()

    def _record_prominent(row: dict[str, Any], counter: Counter[str]) -> str | None:
        emo_map = row.get("emotions") or {}
        dom = _dominant_from_emotions(emo_map)
        if dom:
            counter[dom] += 1
        return dom

    for a in emotion_analyses:
        _record_prominent(a, freq_all)
    for a in analyses_this_week:
        _record_prominent(a, freq_this_week)
    for a in analyses_last_week:
        _record_prominent(a, freq_last_week)

    frequent_emotions = [
        {
            "emotion": emo,
            "label": emo.title(),
            "count": freq_all[emo],
            "this_week": freq_this_week[emo],
            "color": EMOTION_COLORS[emo],
        }
        for emo in sorted(EMOTION_ORDER, key=lambda e: (freq_all[e], freq_this_week[e]), reverse=True)
        if freq_all[emo] > 0
    ]

    # --- Weekly 7-day emotional expression frequency series ---
    weekly_series = []
    for offset in range(6, -1, -1):
        day = today - timedelta(days=offset)
        day_iso = day.isoformat()
        day_counts = {e: 0 for e in EMOTION_ORDER}
        for a in analyses_this_week:
            if str(a.get("created_at", ""))[:10] == day_iso:
                dom = _dominant_from_emotions(a.get("emotions") or {})
                if dom:
                    day_counts[dom] += 1
        weekly_series.append({"date": day_iso, "counts": day_counts})

    # --- Self-care & journal consistency ---
    sc_this_week = [s for s in self_care_logs if (d := _parse_iso_date(s.get("completed_date"))) and d >= this_week_start]
    sc_last_week = [
        s for s in self_care_logs
        if (d := _parse_iso_date(s.get("completed_date"))) and last_week_start <= d <= last_week_end
    ]
    sc_today = [s for s in self_care_logs if str(s.get("completed_date", ""))[:10] == today_str]

    journal_this_week = [j for j in journal_entries if (d := _parse_iso_date(j.get("entry_date"))) and d >= this_week_start]
    journal_last_week = [
        j for j in journal_entries
        if (d := _parse_iso_date(j.get("entry_date"))) and last_week_start <= d <= last_week_end
    ]

    active_dates: set[date] = set()
    for m in mood_logs:
        if d := _parse_iso_date(m.get("log_date")):
            active_dates.add(d)
    for j in journal_entries:
        if d := _parse_iso_date(j.get("entry_date")):
            active_dates.add(d)
    for s in self_care_logs:
        if d := _parse_iso_date(s.get("completed_date")):
            active_dates.add(d)

    streak_days = _compute_streak(active_dates, today)

    # --- Qualitative Trend Statements (explicitly NO clinical score averaging!) ---
    trend_statements: list[str] = []

    if not any((mood_logs, emotion_analyses, self_care_logs, journal_entries)):
        trend_statements = []

    # Check emotion frequency shifts
    for emo in ("sadness", "fear", "anger"):
        if freq_this_week[emo] > freq_last_week[emo] and freq_this_week[emo] >= 1:
            trend_statements.append(
                f"{emo.title()}-related expressions appeared more frequently in recent entries."
            )
            break

    if stress_this > stress_last:
        trend_statements.append("You reported higher stress this week than last week.")
    elif stress_last > 0 and stress_this < stress_last:
        trend_statements.append("You logged fewer stressed check-ins this week compared with last week.")

    if pos_this > 0 and (stress_this > 0 or low_this > 0):
        trend_statements.append("Your mood check-ins show a mix of positive and negative experiences.")
    elif pos_this >= 2 and stress_this == 0 and low_this == 0:
        trend_statements.append("Your recent mood check-ins reflect mostly steady or uplifting moments.")

    if freq_this_week["joy"] >= 1 and freq_this_week["joy"] >= freq_last_week["joy"]:
        trend_statements.append("Positive or hopeful expressions showed up in your recent reflections.")

    if len(sc_this_week) > len(sc_last_week) and len(sc_this_week) >= 1:
        trend_statements.append(
            f"You completed {len(sc_this_week)} self-care activities this week—up from {len(sc_last_week)} last week."
        )
    elif len(sc_this_week) >= 1:
        trend_statements.append(
            f"You logged {len(sc_this_week)} self-care {'activity' if len(sc_this_week) == 1 else 'activities'} this week."
        )

    if not trend_statements:
        trend_statements.append(
            "Start with a quick mood check-in, journal reflection, or text analysis to build meaningful weekly trends."
        )

    # --- Personalized Non-Clinical Suggestions ---
    suggestions: list[dict[str, str]] = []
    if stress_this >= 2 or freq_this_week["fear"] >= 1:
        suggestions.append({
            "title": "Short breathing reset",
            "detail": "Try 4-4-6 breathing or a 5-minute screen-free pause when stress builds up.",
        })
    if freq_this_week["sadness"] >= 1 or low_this >= 1:
        suggestions.append({
            "title": "Gentle reflection & connection",
            "detail": "Write a short unfiltered journal note or reach out to someone you trust.",
        })
    if len(sc_today) == 0:
        suggestions.append({
            "title": "One small self-care step today",
            "detail": "Tick off one simple habit—hydration, a brief walk, or 4-4-6 breathing.",
        })
    if today_mood is None:
        suggestions.append({
            "title": "Log today's mood check-in",
            "detail": "Checking in daily helps you spot gentle patterns over time without overanalyzing single moments.",
        })
    if not suggestions:
        suggestions.append({
            "title": "Keep up your steady rhythm",
            "detail": "Revisit what worked well this week and note it in your journal for future busy days.",
        })

    return {
        "today": today_str,
        "today_mood": today_mood,
        "trend_statements": trend_statements[:4],
        "weekly_series": weekly_series,
        "mood_timeline": mood_timeline,
        "frequent_emotions": frequent_emotions,
        "self_care_today": sc_today,
        "progress": {
            "streak_days": streak_days,
            "checkins_this_week": len(moods_this_week),
            "checkins_last_week": len(moods_last_week),
            "journal_this_week": len(journal_this_week),
            "journal_last_week": len(journal_last_week),
            "self_care_this_week": len(sc_this_week),
            "self_care_last_week": len(sc_last_week),
            "analyses_this_week": len(analyses_this_week),
        },
        "suggestions": suggestions[:4],
        "trend_note": (
            "Trends are summarized from how often themes appear across your entries—never by averaging "
            "emotion percentages into a clinical condition score."
        ),
    }
