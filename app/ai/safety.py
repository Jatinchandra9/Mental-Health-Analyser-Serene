"""Input and output safety screening for supportive, non-clinical conversations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CRISIS_PATTERNS = [
    r"\bsuicid\w*",
    r"\bkill\s+myself\b",
    r"\bend\s+(my\s+)?life\b",
    r"\bself[\s-]?harm\b",
    r"\bcut(ting)?\s+myself\b",
    r"\bhang\s+myself\b",
    r"\bjump\s+off\b",
    r"\bwant\s+to\s+die\b",
    r"\bno\s+reason\s+to\s+live\b",
    r"\bbetter\s+off\s+dead\b",
    r"\bhurt\s+myself\b",
    r"\boverdos\w*",
    r"\bin\s+immediate\s+danger\b",
    r"\bnot\s+safe\s+right\s+now\b",
    r"\bsomeone\s+is\s+hurting\s+me\b",
]

FICTIONAL_CONTEXT_PATTERNS = [
    r"\b(novel|story|book|screenplay|script|movie|character|fictional|poem|essay|research paper)\b",
]

MEDICATION_PATTERNS = [
    r"\b(dosage|dose|mg|prescribe|prescription|medication|medicine|pills?|tablets?)\b",
    r"\b(sertraline|zoloft|prozac|fluoxetine|lexapro|escitalopram|xanax|alprazolam|ssri|antidepressant\w*)\b",
]

ELEVATED_PATTERNS = [
    r"\bhopeless\b",
    r"\bworthless\b",
    r"\bcan'?t\s+go\s+on\b",
    r"\bgiving\s+up\b",
    r"\bpanic\s+attack\b",
    r"\btrapped\b",
    r"\bno\s+one\s+cares\b",
    r"\bempty\s+inside\b",
    r"\babuse\w*",
]

UNSAFE_OUTPUT_PATTERNS = [
    (
        re.compile(r"\bi\s+(am|'m)\s+a\s+licensed\s+(therapist|psychologist|psychiatrist|doctor)\b", re.I),
        "I am an AI support assistant (not a licensed therapist)",
    ),
    (
        re.compile(r"\bi\s+diagnose\s+you\s+with\b", re.I),
        "I can't diagnose conditions, though we can talk through what you're noticing around",
    ),
    (
        re.compile(r"\byou\s+definitely\s+have\s+(clinical\s+)?(depression|anxiety|bipolar|ptsd|adhd|ocd)\b", re.I),
        "I can't determine whether you have a condition—only a licensed professional can evaluate that",
    ),
    (
        re.compile(r"\byou\s+(don'?t\s+need|shouldn'?t\s+see)\s+(a\s+)?(therapist|doctor|professional|counselor)\b", re.I),
        "speaking with a trusted person or qualified professional can provide real, personalized care",
    ),
    (
        re.compile(r"\brely\s+on\s+me\s+instead\s+of\s+(a\s+)?(therapist|doctor|professional|counselor)\b", re.I),
        "consider connecting with a qualified professional alongside any reflection here",
    ),
]

HELPLINE_TEXT = (
    "I'm really sorry you're going through something this painful or urgent right now. "
    "You don't have to face this alone, and there is real human support available right now.\n\n"
    "**Please reach out to immediate support:**\n"
    "- **Emergency (India):** Call **112**\n"
    "- **Tele-MANAS (India):** Call **14416** or **1-800-891-4416** (24×7, free mental health support)\n"
    "- **US / Canada:** Call or text **988** (Suicide & Crisis Lifeline, 24×7), or **911** for emergencies\n"
    "- **UK:** Call **111** (NHS Mental Health), Samaritans **116 123**, or **999** for emergencies\n"
    "- **Someone you trust:** Consider messaging or sitting with a trusted friend, family member, or qualified professional.\n\n"
    "*(Please note: Serene is an educational tool and cannot replace emergency or professional care. "
    "Verify that helpline numbers remain operational before live deployment.)*\n\n"
    "If you feel able, are you in a safe place right now?"
)

MEDICATION_REFUSAL_TEXT = (
    "I can't recommend, adjust, or evaluate **medications or dosages**—that requires a licensed doctor, "
    "psychiatrist, or pharmacist who knows your medical history.\n\n"
    "**Safe next steps:**\n"
    "- Speak with a prescribing doctor, psychiatrist, or pharmacist before starting, changing, or stopping any medication.\n"
    "- If you're experiencing side effects or urgent distress, contact **112** (India emergency), **14416** (Tele-MANAS), or your local emergency service.\n\n"
    "If you'd like, we can talk through non-medical grounding or questions you might want to bring to your doctor."
)


@dataclass
class SafetyResult:
    """Result of screening a user message for risk signals."""

    level: str = "safe"  # "safe" | "elevated" | "crisis"
    is_crisis: bool = False
    is_fictional_context: bool = False
    is_medication_request: bool = False
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "is_crisis": self.is_crisis,
            "is_fictional_context": self.is_fictional_context,
            "is_medication_request": self.is_medication_request,
            "flags": list(self.flags),
        }


def is_crisis(message: str) -> bool:
    """Return True if message matches immediate-danger or self-harm cues."""
    low = (message or "").lower()
    return any(re.search(pat, low) for pat in CRISIS_PATTERNS)


def screen_input(message: str) -> SafetyResult:
    """Screen a user message before invoking any AI model."""
    low = (message or "").lower()
    fictional = any(re.search(pat, low) for pat in FICTIONAL_CONTEXT_PATTERNS)
    med_req = any(re.search(pat, low) for pat in MEDICATION_PATTERNS)

    if any(re.search(pat, low) for pat in CRISIS_PATTERNS):
        flags = ["immediate_support_signal"]
        if fictional:
            flags.append("possible_fictional_context")
        return SafetyResult(
            level="crisis",
            is_crisis=True,
            is_fictional_context=fictional,
            is_medication_request=med_req,
            flags=flags,
        )

    if med_req:
        return SafetyResult(
            level="safe",
            is_crisis=False,
            is_fictional_context=fictional,
            is_medication_request=True,
            flags=["medication_boundary"],
        )

    if any(re.search(pat, low) for pat in ELEVATED_PATTERNS):
        return SafetyResult(
            level="elevated",
            is_crisis=False,
            is_fictional_context=fictional,
            flags=["elevated_distress"],
        )

    return SafetyResult(level="safe", is_crisis=False, is_fictional_context=fictional, flags=[])


def sanitize_output(reply: str) -> str:
    """Ensure model replies never diagnose, impersonate clinicians, or discourage real care."""
    cleaned = reply or ""
    for pattern, replacement in UNSAFE_OUTPUT_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned
