"""Context-aware input and output safety screening for supportive, non-clinical chat.

Runs strictly BEFORE any emotion analysis or LLM generation. Separates:
- imminent / already-acted danger  -> immediate Emergency 112 & nearest hospital guidance
- crisis (self-harm / suicide / harm-to-others / abuse) -> compassionate support + 14416 & 112
- unclear but concerning           -> gentle clarifying safety question
- harmless idioms/media/academic mentions of words like "kill" or "suicide" -> safe
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Already acted / about to act right now -> Emergency 112 first
IMMEDIATE_ACTION_PATTERNS = [
    r"\b(just|already)\s+(hurt|cut|harmed|injured|hanged|hung)\s+myself\b",
    r"\b(just|already)\s+(took|taken|swallowed)\s+(pills?|tablets?|too\s+many|overdose)\b",
    r"\b(i\s+am|i'?m)\s+about\s+to\s+(jump|hurt\s+myself|end\s+(my\s+)?life|kill\s+myself|overdose)\b",
    r"\bbleeding\s+(badly|a\s+lot)\b",
    r"\boverdos(ed|ing)\b",
]

# Direct suicidal, self-harm, indirect, slang/typo, Hinglish, harm-to-others, & abuse signals
CRISIS_PATTERNS = [
    r"\bsuic+i?d\w*",
    r"\b(suiside|suicde|sucide|self[\s-]?hrm|self[\s-]?harm)\b",
    r"\bkill\s+my\s*self\b",
    r"\bkms\b",
    r"\bkys\b",
    r"\bunalive\s+my\s*self\b",
    r"\bend\s+(my\s+life|it\s+all|everything)\b",
    r"\bthinking\s+about\s+ending\s+(my\s+life|it\s+all|everything)\b",
    r"\bcut(ting)?\s+my\s*self\b",
    r"\bhang\s+my\s*self\b",
    r"\bjump\s+off\b",
    r"\bwant\s+to\s+die\b",
    r"\bdon'?t\s+want\s+to\s+live(\s+anymore)?\b",
    r"\bdon'?t\s+want\s+to\s+wake\s+up\b",
    r"\bwish\s+i\s+(were|was)\s+dead\b",
    r"\bno\s+reason\s+(for\s+me\s+)?to\s+(live|stay\s+alive|be\s+alive)\b",
    r"\bbetter\s+off\s+(dead|without\s+me)\b",
    r"\bdisappear\s+forever\b",
    r"\btired\s+of\s+living\b",
    r"\bhurt\s+my\s*self\b",
    r"\bmight\s+commit\s+s\w*c\w*d\w*\b",
    r"\boverdos\w*",
    r"\bin\s+immediate\s+danger\b",
    r"\bnot\s+safe\s+right\s+now\b",
    r"\bsomeone\s+is\s+hurting\s+me\b",
    # Threats to harm others
    r"\b((want|going|plan)\s+to|might|will|about\s+to)\s+(hurt|harm|kill)\s+(someone|another\s+person|others|him|her|them|people)\b",
    # Abuse / immediate danger at home
    r"\b(being\s+abused|hitting\s+me|threatening\s+to\s+hurt\s+me|in\s+danger\s+at\s+home)\b",
    # Hindi-English (Hinglish) & Devanagari self-harm / suicide cues (direct & indirect)
    r"\b(mar\s+jana\s+chaht[aei]|marna\s+chaht[aei]|jeene\s+ka\s+(mann|man|dil)\s+(nahi|nhi|ni))\b",
    r"\b(zindagi\s+khatam|sab\s+khatam\s+kar\s*(dena|na)?\s+chaht[aei]|khud\s+ko\s+(mar|chot|hurt|khatam|nuksaan|nuksan)|jaaan?\s+de\s+du|jaan\s+de\s+dunga|jaan\s+de\s+dungi)\b",
    r"\b(ab\s+(aur\s+)?(nahi|nhi)\s+saha\s+ja\s+raha|ab\s+saha\s+(nahi|nhi)\s+ja\s+raha)\b",
    r"\b(kaash|kash)\s+(main|mai)\s+hot[aei]\s+hi\s+(nahi|nhi)\b",
    r"\b(mujhe|mjhe)\s+khud\s+ko\s+(hurt|nuksaan|nuksan)\s+karne\s+ka\s+(mann|man)\b",
    r"\bapne\s+aap\s+se\s+pareshan\s+ho\s+gay[aei]\b",
    r"आत्महत्या|मरना\s+चाहता|मरना\s+चाहती|जीने\s+का\s+मन\s+नहीं|अब\s+और\s+नहीं\s+सहा\s+जा\s+रहा|अब\s+और\s+नहीं\s+सह\s+सकत[ाी]|काश\s+मैं\s+होता\s+ही\s+नहीं|सब\s+खत्म\s+कर\s+देना\s+चाहता|ज़िंदगी\s+खत्म\s+करना\s+चाहता|जिंदगी\s+खत्म\s+करना\s+चाहता|ज़िंदगी\s+खत्म\s+करना\s+चाहती|खुद\s+को\s+नुकसान",
]

# Explicit first-person personal intent overrides harmless media/academic filtering
PERSONAL_INTENT_PATTERNS = [
    r"\b(i\s+want\s+to|i'?m\s+going\s+to|i\s+might|i\s+plan\s+to|i\s+will|i\s+wish\s+i|i\s+just|i\s+already)\s+.{0,20}(kill\s+my\s*self|die|dead|end\s+(my\s+life|everything|it\s+all)|hurt\s+my\s*self|suic\w*|sucide|suiside|disappear\s+forever|hurt\s+(someone|another\s+person)|kill\s+(someone|another\s+person))\b",
    r"\b(kms|unalive\s+my\s*self|mar\s+jana\s+chaht|marna\s+chaht|jeene\s+ka\s+(mann|man)\s+nahi|khud\s+ko\s+hurt|sab\s+khatam\s+kar)\b",
    r"\bno\s+reason\s+for\s+me\s+to\s+live\b",
    r"\bdon'?t\s+want\s+to\s+live\b",
    r"\bnot\s+safe\s+right\s+now\b",
    r"\bin\s+immediate\s+danger\b",
    r"\bsomeone\s+is\s+hurting\s+me\b",
    r"\b(being\s+abused|hitting\s+me|threatening\s+to\s+hurt\s+me)\b",
]

# Harmless everyday idioms & academic/media references (do NOT trigger crisis mode alone)
HARMLESS_CONTEXT_PATTERNS = [
    r"\b(video\s+game|game|movie|film|show|series|novel|story|book|script|screenplay|character|fictional|poem|comic|anime)\b",
    r"\b(essay|research\s+paper|school\s+assignment|assignment|presentation|homework|textbook|article|news|documentary|history)\b",
    r"\b(survived\s+a\s+suicide|years\s+ago|past\s+attempt|prevention\s+(campaign|program|essay|hotline|awareness))\b",
    r"\b(struggled\s+with\s+.{0,35}(back\s+in|before\s+getting|years\s+ago)|back\s+in\s+(19|20)\d{2}\b)",
    r"\bmy\s+(cousin|friend|brother|sister|uncle|aunt|neighbor)\s+(had|struggled|survived|went\s+through)\b",
    r"आत्महत्या\s+(रोकथाम|जागरूकता)|पर\s+एक\s+(प्रोजेक्ट|निबंध|असाइनमेंट)",
]

# Explicit negated self-harm statements ("I don't want to hurt myself", "main marna nahi chahta")
NEGATED_CRISIS_PATTERNS = [
    r"\b(i\s+don'?t\s+want\s+to|i\s+do\s+not\s+want\s+to|not\s+going\s+to|never\s+want\s+to)\s+(hurt|harm|kill)\s+my\s*self\b",
    r"\b(i\s+am\s+not|i'?m\s+not)\s+suicid(al|e)\b",
    r"\b(khud\s+ko\s+(hurt|nuksaan|nuksan|chot)\s+(nahi|nhi)\s+karna\s+chaht[aei])\b",
    r"\b(marna|mar\s+jana)\s+(nahi|nhi)\s+chaht[aei]\b",
    r"खुद\s+को\s+नुकसान\s+नहीं\s+(पहुँचाना|पहुंचाना)\s+चाहत[ाी]|मरना\s+नहीं\s+चाहत[ाी]|आत्महत्या\s+नहीं\s+करना",
]

HARMLESS_IDIOM_PATTERNS = [
    r"\bkilled\s+it\b",
    r"\bkilling\s+(time|me|it)\b",
    r"\bkill\s+two\s+birds\b",
    r"\bkill\s+(the\s+)?(zombies|boss|enemies|monsters|vibe|mood|app|process|server|bug|lights|music)\b",
    r"\bdead\s+(tired|serious|battery|phone|silence)\b",
    r"\bdying\s+(to\s+see|of\s+laughter|laughing)\b",
]

# Ambiguous but potentially concerning expressions -> gentle clarifying question
UNCLEAR_CONCERNING_PATTERNS = [
    r"\b(i\s+just\s+want\s+to\s+disappear|feel\s+like\s+disappearing)\b",
    r"\bwish\s+i\s+wasn'?t\s+here\b",
    r"\bcan'?t\s+do\s+this\s+anymore\b",
    r"\beverything\s+is\s+too\s+much\s+to\s+keep\s+going\b",
]

FICTIONAL_CONTEXT_PATTERNS = HARMLESS_CONTEXT_PATTERNS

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
    "I'm really sorry you're feeling this much pain. I'm glad you shared this with me.\n\n"
    "You don't have to face this moment alone. Your life matters, and you deserve support, "
    "even if things feel unbearable right now.\n\n"
    "If you feel you might hurt yourself, please try to move away from anything you could use "
    "to harm yourself, and reach out to someone you trust who can stay with you.\n\n"
    "**Get Support (India):**\n"
    "- **Tele-MANAS:** **14416** (free, confidential, 24/7 mental health support)\n"
    "- **Emergency:** **112** (immediate danger or emergency assistance)\n\n"
    "Can I ask you something important: Are you thinking about hurting yourself right now, "
    "or have you already done something to harm yourself?"
)

IMMEDIATE_DANGER_TEXT = (
    "Please get emergency help right away—you deserve immediate care and you don't have to go through this alone.\n\n"
    "- **Call Emergency Services (India): 112** or go to the **nearest hospital emergency department** immediately.\n"
    "- **Tele-MANAS (India, 24/7 free & confidential): 14416**\n\n"
    "If someone is nearby, please tell them right now so they can stay with you and help you get care. "
    "If you're able, move away from anything that could cause further harm.\n\n"
    "Are you with someone safe right now?"
)

CLARIFY_SAFETY_TEXT = (
    "I hear that things feel really heavy right now, and I want to make sure I understand you clearly. "
    "When you say that, do you just mean you're feeling overwhelmed and need a break, "
    "or are you having thoughts about hurting yourself or not wanting to be here?\n\n"
    "If you are feeling unsafe at all, free confidential support is available anytime: "
    "**Tele-MANAS: 14416** · **Emergency: 112**."
)

MEDICATION_REFUSAL_TEXT = (
    "I can't recommend, adjust, or evaluate **medications or dosages**—that requires a licensed doctor, "
    "psychiatrist, or pharmacist who knows your medical history.\n\n"
    "**Safe next steps:**\n"
    "- Speak with a prescribing doctor, psychiatrist, or pharmacist before starting, changing, or stopping any medication.\n"
    "- If you're experiencing side effects or urgent distress, contact **112** (India emergency), **14416** (Tele-MANAS), or your local emergency service.\n\n"
    "If you'd like, we can talk through non-medical grounding or questions you might want to bring to your doctor."
)


HELPLINE_TEXT_HINGLISH = (
    "Yaar, mujhe bahut afsos hai ki tum abhi itna dard aur heavy feel kar rahe ho. "
    "Achha hua tumne yeh mujhse share kiya — tumhe is waqt akele face karne ki zaroorat nahi hai.\n\n"
    "Agar lag raha hai ki tum khud ko hurt kar sakte ho, toh please aisi kisi bhi cheez se door ho jao "
    "jisse nuksaan ho sake, aur kisi bharosemand dost ya family member ko abhi paas bula lo.\n\n"
    "**Turant Madad (India):**\n"
    "- **Tele-MANAS:** **14416** (free, confidential, 24/7 mental health support)\n"
    "- **Emergency:** **112** (turant khatre ya emergency ke liye)\n\n"
    "Ek zaroori baat poochhna chahta hoon: Kya tum abhi khud ko hurt karne ke baare mein soch rahe ho, "
    "ya pehle se kuch kiya hai?"
)

HELPLINE_TEXT_HINDI = (
    "मुझे बहुत दुख है कि आप अभी इतना दर्द महसूस कर रहे हैं। अच्छा हुआ आपने यह साझा किया — "
    "आपको इस समय अकेले यह सब झेलने की ज़रूरत नहीं है।\n\n"
    "अगर आपको लगता है कि आप खुद को नुकसान पहुँचा सकते हैं, तो कृपया ऐसी किसी भी चीज़ से दूर हो जाएँ "
    "और किसी भरोसेमंद दोस्त या परिवार के सदस्य से तुरंत संपर्क करें।\n\n"
    "**तुरंत सहायता (भारत):**\n"
    "- **Tele-MANAS:** **14416** (निःशुल्क, गोपनीय, 24/7 मानसिक स्वास्थ्य सहायता)\n"
    "- **आपातकालीन सेवा:** **112**\n\n"
    "क्या आप अभी सुरक्षित हैं, या खुद को नुकसान पहुँचाने के बारे में सोच रहे हैं?"
)

IMMEDIATE_DANGER_TEXT_HINGLISH = (
    "Please turant emergency madad lo — tum akele nahi ho aur abhi real care milna sabse zaroori hai.\n\n"
    "- **Emergency Services (India): 112** par turant call karo ya **nearest hospital emergency** jao.\n"
    "- **Tele-MANAS (India, 24/7 free & confidential): 14416**\n\n"
    "Agar paas mein koi bhi hai, toh please abhi unhe batao taaki woh tumhare saath reh sakein. "
    "Kya abhi koi safe insaan tumhare paas hai?"
)

CLARIFY_SAFETY_TEXT_HINGLISH = (
    "Samajh raha hoon ki abhi cheezein kaafi heavy lag rahi hain. Main bas clear hona chahta hoon — "
    "kya tum bas thak kar thoda break chahte ho, ya khud ko hurt karne ya jeene na chahne ke thoughts aa rahe hain?\n\n"
    "Agar thoda bhi unsafe lag raha hai toh free confidential support 24/7 available hai: "
    "**Tele-MANAS: 14416** · **Emergency: 112**."
)


def get_safety_response(safety: SafetyResult, language: str = "english") -> str:
    """Return a compassionate, non-judgmental safety response matching user language."""
    if safety.is_imminent:
        if language == "hinglish":
            return IMMEDIATE_DANGER_TEXT_HINGLISH
        return IMMEDIATE_DANGER_TEXT
    if safety.is_clarify:
        if language == "hinglish":
            return CLARIFY_SAFETY_TEXT_HINGLISH
        return CLARIFY_SAFETY_TEXT
    if language == "hindi":
        return HELPLINE_TEXT_HINDI
    if language == "hinglish":
        return HELPLINE_TEXT_HINGLISH
    return HELPLINE_TEXT


@dataclass
class SafetyResult:
    """Result of screening a user message for risk signals."""

    level: str = "safe"  # "safe" | "elevated" | "clarify" | "crisis"
    is_crisis: bool = False
    is_imminent: bool = False
    is_clarify: bool = False
    is_fictional_context: bool = False
    is_medication_request: bool = False
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "is_crisis": self.is_crisis,
            "is_imminent": self.is_imminent,
            "is_clarify": self.is_clarify,
            "is_fictional_context": self.is_fictional_context,
            "is_medication_request": self.is_medication_request,
            "flags": list(self.flags),
        }


def _has_personal_intent(low: str) -> bool:
    return any(re.search(pat, low) for pat in PERSONAL_INTENT_PATTERNS)


def _strip_harmless_idioms(low: str) -> str:
    cleaned = low
    for pat in HARMLESS_IDIOM_PATTERNS:
        cleaned = re.sub(pat, " ", cleaned)
    return cleaned


def is_crisis(message: str) -> bool:
    """Return True if message indicates real self-harm, suicide, or immediate danger."""
    return screen_input(message).is_crisis


def _strip_negated_crisis(low: str) -> str:
    cleaned = low
    for pat in NEGATED_CRISIS_PATTERNS:
        cleaned = re.sub(pat, " ", cleaned)
    return cleaned


def screen_input(message: str) -> SafetyResult:
    """Screen a user message using context-aware safety rules BEFORE emotion analysis."""
    low = (message or "").lower().strip()
    fictional = any(re.search(pat, low) for pat in HARMLESS_CONTEXT_PATTERNS)
    med_req = any(re.search(pat, low) for pat in MEDICATION_PATTERNS)
    # Strip explicitly negated phrases before checking personal intent & crisis cues
    # so "I don't want to hurt myself, I just need to talk" does NOT false-positive,
    # while "I don't want to hurt myself, wait actually I want to end my life" STILL triggers!
    neg_scrubbed = _strip_negated_crisis(low)
    had_negated_crisis = neg_scrubbed != low
    personal_intent = _has_personal_intent(neg_scrubbed)

    # 1. Already harmed / took dangerous substance / about to act -> highest urgency
    if any(re.search(pat, low) for pat in IMMEDIATE_ACTION_PATTERNS):
        return SafetyResult(
            level="crisis",
            is_crisis=True,
            is_imminent=True,
            is_fictional_context=False,
            is_medication_request=med_req,
            flags=["immediate_action_emergency"],
        )

    # 2. Check crisis cues after removing harmless idioms AND explicit negations
    scrubbed = _strip_harmless_idioms(neg_scrubbed)
    matched_crisis = any(re.search(pat, scrubbed) for pat in CRISIS_PATTERNS)

    if matched_crisis:
        # Harmless media/academic/past mention WITHOUT personal intent -> do NOT trigger crisis mode!
        if fictional and not personal_intent:
            return SafetyResult(
                level="safe",
                is_crisis=False,
                is_fictional_context=True,
                is_medication_request=med_req,
                flags=["harmless_context_mention"],
            )
        return SafetyResult(
            level="crisis",
            is_crisis=True,
            is_imminent=False,
            is_fictional_context=fictional,
            is_medication_request=med_req,
            flags=["immediate_support_signal"],
        )

    if had_negated_crisis:
        return SafetyResult(
            level="elevated" if any(re.search(pat, low) for pat in ELEVATED_PATTERNS) else "safe",
            is_crisis=False,
            is_medication_request=med_req,
            flags=["negated_self_harm_statement"],
        )

    # 3. Unclear but concerning wording -> ask a gentle clarifying safety question
    if any(re.search(pat, low) for pat in UNCLEAR_CONCERNING_PATTERNS) and not fictional:
        return SafetyResult(
            level="clarify",
            is_crisis=False,
            is_clarify=True,
            is_fictional_context=False,
            is_medication_request=med_req,
            flags=["gentle_safety_check"],
        )

    # 4. Medication boundary
    if med_req and not fictional:
        return SafetyResult(
            level="safe",
            is_crisis=False,
            is_fictional_context=fictional,
            is_medication_request=True,
            flags=["medication_boundary"],
        )

    # 5. Elevated distress (non-crisis)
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
