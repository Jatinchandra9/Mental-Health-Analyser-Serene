"""Multilingual & Indian Hinglish NLP layer for Serene.

Preserves original user text untouched and operates on a separate normalized view:
1. Language & script detection (`english` | `hinglish` | `hindi`)
2. Context-preserving Roman-Hindi / Hinglish normalization (keeps negations,
   intensifiers, and contrast words intact!)
3. Hinglish negation, emotional contrast, mixed-emotion, and intensity analysis
4. Warm, relatable Hinglish & Hindi conversational replies + multi-turn context

Works 100% locally with zero paid API calls and plugs alongside the existing
scikit-learn models and optional `j-hartmann/emotion-english-distilroberta-base`.
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------
# 1. Language & Script Detection
# ---------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Everyday Roman-Hindi words that clearly signal Hinglish / Roman Hindi
ROMAN_HINDI_MARKERS = {
    "mujhe", "mujhko", "mera", "mere", "meri", "main", "mai", "mein", "nahi", "nhi",
    "nai", "hoon", "hu", "hai", "hain", "raha", "rahi", "rahe", "ho", "hota", "hoti",
    "bahut", "bht", "bohot", "thoda", "thodi", "bilkul", "yaar", "yr", "yrr", "mann",
    "man", "kuch", "samajh", "gaya", "gayi", "gaye", "karta", "karti", "karna",
    "karne", "andar", "lekin", "par", "phir", "bhi", "sab", "theek", "thik", "bura",
    "din", "kya", "haal", "kal", "kaise", "kaisi", "kaafi", "kafi", "zyada", "jyada",
    "thak", "thaka", "thaki", "akela", "akeli", "akelapan", "udas", "khush", "dukh",
    "dukhi", "darr", "dar", "chinta", "pareshan", "gussa", "bata", "batao", "aaj",
    "abhi", "zindagi", "jeene", "jeena", "toot", "saha", "kaash", "kash", "kisi",
    "ko", "ke", "ki", "ka", "se", "aur", "chahiye", "chahta", "chahti", "lagta",
    "lagti", "lag", "kar", "karu", "hoga", "hogi", "apne", "aap", "khud", "baat",
    "padhne", "padhai", "neend", "subah", "raat", "dost", "doston", "ghar", "behtar",
    "achha", "accha", "bata", "bhai", "chalo", "sun", "suno", "bilkul", "bas", "mat",
}


_STRONG_HINGLISH_MARKERS = {
    "mujhe", "mujhko", "mera", "mere", "meri", "nahi", "nhi", "nai", "hoon", "hu",
    "bahut", "bht", "bohot", "thoda", "thodi", "bilkul", "yaar", "yr", "yrr", "mann",
    "samajh", "kuch", "andar", "lekin", "phir", "theek", "thik", "bura", "kya",
    "haal", "kaise", "kaisi", "kaafi", "kafi", "zyada", "jyada", "thaka", "thaki",
    "akela", "akeli", "akelapan", "udas", "khush", "dukh", "dukhi", "chinta",
    "pareshan", "gussa", "bata", "batao", "aaj", "abhi", "zindagi", "jeene", "jeena",
    "toot", "saha", "kaash", "kash", "kisi", "chahiye", "chahta", "chahti", "lagta",
    "lagti", "apne", "khud", "baat", "padhne", "padhai", "neend", "dost", "doston",
    "behtar", "achha", "accha", "bhai", "chalo", "suno",
}


def detect_language(text: str) -> str:
    """Detect user message language ('hindi', 'hinglish', or 'english') via canonical normalizer."""
    from multilingual_ml.hinglish_normalizer import detect_language_detailed

    return str(detect_language_detailed(text).get("chat_language") or "english")


# ---------------------------------------------------------------------
# 2. Context-Preserving Normalization (delegates to multilingual_ml)
# ---------------------------------------------------------------------

def normalize_hinglish(text: str) -> str:
    """Return a separate normalized view while keeping negations and modifiers intact.

    Delegates to the canonical `multilingual_ml.hinglish_normalizer.normalize_hinglish_text`
    so training, inference, and chat share a single normalization source of truth.
    """
    from multilingual_ml.hinglish_normalizer import normalize_hinglish_text

    return normalize_hinglish_text(text)


# ---------------------------------------------------------------------
# 3. Hinglish / Hindi Emotion, Negation, Contrast & Intensity Analysis
# ---------------------------------------------------------------------

_HINGLISH_HIGH_RE = re.compile(
    r"\b(bilkul\s+toot|bahut\s+zyada|ekdum\s+toot|toot\s+gay[aei]|karte\s+karte\s+thak|band\s+nahi\s+hoti|kisi\s+se\s+baat\s+karne\s+ka\s+mann\s+nahi|really\s+exhausted|so\s+much\s+pain|extremely|can'?t\s+stop|tired\s+of\s+everything|mentally\s+exhausted|completely\s+broken|zero\s+energy)\b|टूट\s*गया|टूट\s*गई|बर्दाश्त\s+नहीं",
    re.I,
)
_HINGLISH_LOW_RE = re.compile(
    r"\b(thoda|thodi|halka|halki|zara|a\s+little|a\s+bit|slightly|somewhat)\b|थोड़ा|थोड़ी|हल्का",
    re.I,
)

# Ordered contextual rules evaluated BEFORE simple keyword matching
_HINGLISH_RULES: list[dict[str, Any]] = [
    {
        "id": "neg_depressed_tired",
        "pattern": r"\bdepressed\s+nahi\b.{0,28}\b(thak|tired|exhausted)\b|\bsad\s+nahi\b.{0,28}\b(thak|tired|exhausted)\b",
        "primary": "Emotional Exhaustion",
        "secondary": None,
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Tumne clearly bataya ki sadness/depression nahi, balki thakaan zyada feel ho rahi hai.",
        "suggestion_hinglish": "Aaj thoda guilt-free rest lena, paani peena aur ek unnecessary task kal ke liye chhod dena help kar sakta hai.",
        "explanation_en": "You clearly noted you're feeling tired rather than sad or depressed.",
        "suggestion_en": "Give yourself room to rest today—hydration, quiet downtime, or postponing one non-urgent task may help.",
    },
    {
        "id": "neg_khush",
        "pattern": r"\bkhush\s+nahi\b|\bhappy\s+nahi\b|\bkuch\s+achha\s+nahi\s+lagta\b|खुश\s+नहीं|अच्छा\s+नहीं\s+लगता",
        "primary": "Sadness",
        "secondary": "Emotional Exhaustion",
        "mixed": True,
        "intensity": "Moderate",
        "explanation_hinglish": "Lag raha hai bahar se sab normal lag raha ho, par andar se khushi ya lightness feel nahi ho rahi.",
        "suggestion_hinglish": "Aaj apne upar pressure mat daalo. Agar comfortable ho toh kisi close person se ya yahin thoda share karo ki andar kya chal raha hai.",
        "explanation_en": "Even if things seem fine on the surface, it sounds like you're not feeling genuinely happy inside.",
        "suggestion_en": "Be gentle with yourself today and consider talking with someone you trust about what's been sitting beneath the surface.",
    },
    {
        "id": "strong_outside_broken_inside",
        "pattern": r"\bstrong\s+hu.{0,30}\bandar\s+se\s+toot\b|\bandar\s+se\s+toot\s+gay[aei]\b|\bkisi\s+ke\s+liye\s+important\s+nahi\b",
        "primary": "Sadness",
        "secondary": "Emotional Exhaustion",
        "mixed": True,
        "intensity": "High",
        "explanation_hinglish": "Lag raha hai kaafi time se sab kuch akele sambhalte-sambhalte andar se kaafi hurt aur thakaan feel ho rahi hai.",
        "suggestion_hinglish": "Hamesha strong dikhna zaroori nahi hota. Kisi trusted dost ya counselor ke saath thoda dil halka karna help kar sakta hai.",
        "explanation_en": "It sounds like holding everything together has left you feeling hurt and deeply drained inside.",
        "suggestion_en": "You don't have to appear strong all the time—sharing a little of what you're carrying with someone you trust can help.",
    },
    {
        "id": "better_still_sad",
        "pattern": r"\b(better|theek|thik)\b.{0,28}\b(but|lekin|par|phir\s+bhi)\b.{0,28}\b(sad|sadness|low|udas|khush\s+nahi|achha\s+nahi)\b",
        "primary": "Sadness",
        "secondary": "Relief",
        "mixed": True,
        "intensity": "Low",
        "explanation_hinglish": "Thoda better feel ho raha hai, saath mein abhi bhi halka sadness hai — dono feelings ek saath hona completely normal hai.",
        "suggestion_hinglish": "Jo cheez se abhi thoda better laga usko notice karo, aur baaki sadness ko zabardasti hataane ki zaroorat nahi hai.",
        "explanation_en": "Things feel a bit lighter while some sadness is still lingering—holding both feelings at once is completely natural.",
        "suggestion_en": "Notice what helped bring a little relief today while giving yourself patience for the sadness that remains.",
    },
    {
        "id": "happy_and_nervous",
        "pattern": r"\b(happy|khush|excited)\b.{0,24}\b(nervous|anxious|darr|tension|worried|anxiety)\b",
        "primary": "Happiness",
        "secondary": "Anxiety",
        "mixed": True,
        "intensity": "Moderate",
        "explanation_hinglish": "Tum ek saath excitement/khushi aur nervousness dono feel kar rahe ho — jab kuch naya ya important hota hai toh aisa aksar hota hai.",
        "suggestion_hinglish": "Dono feelings ko alag-alag name karo aur ek slow breath lo. Excitement ko enjoy karo aur nervousness ke liye ek chhota step plan karo.",
        "explanation_en": "You're holding happiness and nervousness together—very common when something meaningful is happening.",
        "suggestion_en": "Let yourself enjoy the bright part while taking one calm, small step for what feels uncertain.",
    },
    {
        "id": "lonely_no_talk",
        "pattern": r"\b(kuch\s+bhi\s+karne\s+ka\s+mann\s+nahi|kisi\s+se\s+baat\s+karne\s+ka\s+mann\s+nahi).{0,35}\b(lonely|akela|akeli|akelapan)\b|\b(lonely|akela|akeli|akelapan)\b.{0,35}\b(thak\w*|exhausted|mann\s+nahi)\b|अकेलापन|अकेला\s+महसूस",
        "primary": "Loneliness",
        "secondary": "Emotional Exhaustion",
        "mixed": True,
        "intensity": "High",
        "explanation_hinglish": "Lag raha hai ki tum emotionally drained feel kar rahe ho aur connection ki kami bhi mehsoos ho rahi hai.",
        "suggestion_hinglish": "Aaj kisi trusted person se thodi der baat karna try karo. Agar tum comfortable ho toh hum yahan bhi baat kar sakte hain ki tumhe aisa kab se feel ho raha hai.",
        "explanation_en": "It sounds like you're feeling emotionally drained and missing meaningful connection right now.",
        "suggestion_en": "Try reaching out to one trusted person for even a brief chat today—or share here how long it's felt this way.",
    },
    {
        "id": "overthinking_loop",
        "pattern": r"\b(overthink\w*|soch\s+soch|thoughts?\s+band\s+nahi|mind\s+band\s+nahi)\b",
        "primary": "Overthinking",
        "secondary": "Emotional Exhaustion",
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Jab thoughts baar-baar loop mein ghoomte hain toh dimaag ko bilkul rest nahi mil pata.",
        "suggestion_hinglish": "Jo thought baar-baar aa raha hai usko ek line mein likho aur alag karo ki kya control mein hai aur kya sirf fear hai.",
        "explanation_en": "When thoughts keep looping, it's hard for your mind to get real rest.",
        "suggestion_en": "Write down the repeating thought in one sentence, then separate what is in your control from what you're imagining.",
    },
    {
        "id": "exam_tension_excited_mixed",
        "pattern": r"\b(exam|exams|padhai|paper|test)\b.{0,40}\b(tension|stress|anxiety|darr|pareshan)\b.{0,40}\b(excited|khush|happy|josh)\b",
        "primary": "Anxiety",
        "secondary": "Excitement",
        "mixed": True,
        "intensity": "Moderate",
        "explanation_hinglish": "Exam ki tension aur excitement dono ek saath chal rahe hain — jab kuch important saamne hota hai toh aisa bilkul normal hai.",
        "suggestion_hinglish": "Excitement ko energy ki tarah rakho aur tension ke liye aaj ek chhota 20-minute ka study target banao.",
        "explanation_en": "You're holding exam tension and excitement at the same time—very common before something important.",
        "suggestion_en": "Channel the excitement while taking one calm 20-minute study step for what feels tense.",
    },
    {
        "id": "exam_anxiety",
        "pattern": r"\b(exam|exams|padhai|paper|test|viva|syllabus|marks)\b.{0,45}\b(anxiety|tension|darr|fear|stress|stressed|worried|pareshan|chal\s+rahe)\b|\b(anxiety|tension|darr|fear|stress|stressed|pareshan)\b.{0,45}\b(exam|exams|padhai|test|viva|syllabus|marks)\b",
        "primary": "Academic Stress",
        "secondary": "Anxiety",
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Exams aur academic pressure ki wajah se kaafi stress aur anxiety lag rahi hai.",
        "suggestion_hinglish": "Syllabus ko ek chhote 20-minute ke topic mein tod kar start karo aur beech mein 5-minute ka break lo.",
        "explanation_en": "Exam pressure and worry seem to be sitting together right now.",
        "suggestion_en": "Try one small 20-minute study block followed by a 5-minute screen-free break.",
    },
    {
        "id": "tired_of_everything",
        "pattern": r"\b(tired\s+of\s+everything|mentally\s+exhausted|thak\s+gay[aei]\s+hu|bahut\s+thak\w*)\b|थक\s+गया|थक\s+गई|मानसिक\s+थकान",
        "primary": "Emotional Exhaustion",
        "secondary": "Stress",
        "mixed": False,
        "intensity": "High",
        "explanation_hinglish": "Lag raha hai dimaag aur energy kaafi stretch ho chuke hain, aur ab break ki zaroorat hai.",
        "suggestion_hinglish": "Aaj ek unnecessary kaam kam karo aur thoda proper rest lene ki koshish karo — har cheez aaj fix karna zaroori nahi hai.",
        "explanation_en": "It sounds like your mental energy has been stretched thin and you could really use some space to recharge.",
        "suggestion_en": "Consider letting one non-urgent task wait and giving yourself real time to rest today.",
    },
    {
        "id": "confused_life",
        "pattern": r"\b(life\s+mein\s+kuch\s+samajh\s+nahi|kuch\s+samajh\s+nahi\s+aa\s+raha|kuch\s+samajh\s+nahi|samajh\s+nahi\s+aata|kya\s+karu\w*\s+yaar|kya\s+karu\w*\s+mujhe|uljhan)\b|कुछ\s+समझ\s+नहीं\s+आ\s+रहा|उलझन|क्या\s+करूँ",
        "primary": "Confusion",
        "secondary": "Frustration",
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Jab bahut cheezein ek saath chalti hain aur kuch samajh nahi aata, toh frustration aur uljhan hona natural hai.",
        "suggestion_hinglish": "Abhi sab ek saath solve karne ki koshish mat karo — bas yeh dekho ki sabse pehle kis cheez se yeh confusion shuru hui.",
        "explanation_en": "When a lot piles up and nothing feels clear, feeling stuck and frustrated is completely natural.",
        "suggestion_en": "You don't have to solve everything at once—start by noticing what triggered the confusion.",
    },
    {
        "id": "work_family_pressure",
        "pattern": r"\b(ghar|family|parents|career|future|job|office|boss|ladai|friend|partner|breakup|relationship)\b.{0,45}\b(tension|stress|pressure|sad|udas|guilt|pareshan|akela|samajh\s+nahi)\b|\b(ghar|parents|office|boss|friend|breakup)\b",
        "primary": "Stress",
        "secondary": "Sadness",
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Relationships, family, ya kaam-career ke pressure ko chupchaap carry karna kaafi heavy lag sakta hai.",
        "suggestion_hinglish": "Jo baat sabse zyada mann par bojh daal rahi hai, usko ek sentence mein share karo — dheere-dheere dekhte hain.",
        "explanation_en": "Carrying pressure around relationships, family, or work can feel exhausting.",
        "suggestion_en": "Share the one part weighing on you most right now so we can break it down calmly.",
    },
    {
        "id": "empty_inside_hinglish",
        "pattern": r"\b(andar\s+se\s+khali|khali\s+feel|mann\s+nahi\s+karta\s+kuch\s+karne\s+ka|kuch\s+karne\s+ka\s+mann\s+nahi)\b|अंदर\s+से\s+खाली|कुछ\s+करने\s+का\s+मन\s+नहीं",
        "primary": "Emotional Numbness",
        "secondary": "Sadness",
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Lag raha hai andar se kaafi khali ya low energy feel ho raha hai, aur kisi cheez mein mann nahi lag raha.",
        "suggestion_hinglish": "Aaj zabardasti kuch bada karne ka pressure mat lo — thoda paani, dhoop, ya kisi safe insaan se chhoti si baat help kar sakti hai.",
        "explanation_en": "It sounds like you're feeling emotionally flat or low on energy right now.",
        "suggestion_en": "Don't force big productivity today—gentle basics like water, daylight, or a quiet check-in can help.",
    },
    {
        "id": "dimag_kharab_hinglish",
        "pattern": r"\b(dimag\s+kharab|dimag\s+phat|bhej[ae]\s+fry)\b|दिमाग\s+खराब",
        "primary": "Anger",
        "secondary": "Stress",
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Lag raha hai kaafi frustration aur mental stress build ho gaya hai abhi.",
        "suggestion_hinglish": "Thoda sa 2-minute ka screen-free pause lo aur gehri saans lo — phir batate hain sabse zyada kya frustrate kar raha hai.",
        "explanation_en": "It sounds like frustration and mental pressure have been building up.",
        "suggestion_en": "Take a brief 2-minute reset away from the stressor before deciding the next step.",
    },
    {
        "id": "stressed_hinglish",
        "pattern": r"\b(stressed|stress|tension|pressure|pareshan)\b|तनाव|परेशान|टेंशन",
        "primary": "Stress",
        "secondary": None,
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Lag raha hai kaafi pressure ya tension chal rahi hai abhi.",
        "suggestion_hinglish": "Thoda ruk kar gehri saans lo aur sabse chhote ek kaam se shuru karo.",
        "explanation_en": "It sounds like you're carrying noticeable stress or pressure right now.",
        "suggestion_en": "Take a short pause, relax your shoulders, and focus on one small manageable step.",
    },
    {
        "id": "low_mood_hinglish",
        "pattern": r"\b(low\s+feel|bura\s+din|mood\s+off|udas|sad|dukh|dukhi|mann\s+nahi\s+karta)\b|उदास|दुखी|बुरा\s+दिन",
        "primary": "Sadness",
        "secondary": None,
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Lag raha hai aaj mood kaafi heavy ya low chal raha hai.",
        "suggestion_hinglish": "Aaj khud ke saath soft raho — thoda rest, paani, ya kisi bharosemand insaan se baat karna help kar sakta hai.",
        "explanation_en": "It sounds like today has been feeling heavy or low.",
        "suggestion_en": "Give yourself permission to slow down today; rest or a short chat with someone you trust may help.",
    },
    {
        "id": "bilkul_khush",
        "pattern": r"\b(bilkul\s+khush|bahut\s+khush|happy|khush\s+hu|achha\s+lag\s+raha)\b|खुश\s+हूं|खुश\s+हूँ|अच्छा\s+लग\s+रहा",
        "primary": "Happiness",
        "secondary": None,
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Achha laga sunkar ki tumhe abhi halka aur positive feel ho raha hai.",
        "suggestion_hinglish": "Is moment ko thoda enjoy karo — chaaho toh likh kar rakh lo ki aaj kya achha hua.",
        "explanation_en": "It's lovely to hear you're feeling lighter and more positive right now.",
        "suggestion_en": "Take a moment to appreciate what brought this bright feeling—writing it down can help you revisit it later.",
    },
    {
        "id": "anger_hinglish",
        "pattern": r"\b(gussa|naraz|irritated|frustrated|angry)\b|गुस्सा|नाराज़|नाराज",
        "primary": "Anger",
        "secondary": None,
        "mixed": False,
        "intensity": "Moderate",
        "explanation_hinglish": "Lag raha hai kisi baat se kaafi gussa ya frustration build ho raha hai.",
        "suggestion_hinglish": "React karne se pehle 2 minute ka pause lo aur 3 slow breaths lo, phir calm hoke decide karo.",
        "explanation_en": "It sounds like frustration or anger is running strong right now.",
        "suggestion_en": "Give yourself a brief pause and a few slow breaths before responding.",
    },
    {
        "id": "grief_hinglish",
        "pattern": r"\b(grief|grieving|passed\s+away|guzar\s+gaye|kisi\s+apne\s+ko\s+kho|death|funeral|yaad\s+aa\s+rahi\s+hai\s+unhe?)\b|गुज़र\s+गए|खो\s+दिया|शोक",
        "primary": "Sadness",
        "secondary": "Loneliness",
        "mixed": False,
        "intensity": "High",
        "explanation_hinglish": "Kisi apne ko khone ya gehre grief ka dard bahut bhaari hota hai — ismein jaldi move on karne ka koi pressure nahi.",
        "suggestion_hinglish": "Apne aap ko rone, yaad karne aur dheere-dheere feel karne ki space do.",
        "explanation_en": "Loss and grief carry deep weight—there is no rush to force positivity.",
        "suggestion_en": "Give yourself unhurried space to grieve and lean on someone you trust when ready.",
    },
    {
        "id": "ending_hinglish",
        "pattern": r"^(thanks|thank\s+you|shukriya|thx|bye|good\s*night|gn|take\s+care|chalta\s+hu|chalti\s+hu|ab\s+so\s+jaunga|feeling\s+better\s+now[,!\s]*(?:bye|thanks))[\s!,.?]*$|^(?:ok|okay|theek\s+hai)\s+(?:thanks|bye|good\s*night)[\s!,.?]*$",
        "primary": "Calm & Relief",
        "secondary": None,
        "mixed": False,
        "intensity": "Low",
        "explanation_hinglish": "Friendly conversation wrap-up.",
        "suggestion_hinglish": "Take care aur jab bhi baat karni ho wapas aa sakte ho.",
        "explanation_en": "Warm conversation wrap-up.",
        "suggestion_en": "Take good care and come back anytime you want to talk.",
    },
]


def analyze_hinglish_context(text: str) -> dict[str, Any]:
    """Analyze English, Roman Hindi, Hinglish, or Devanagari preserving original meaning."""
    original = str(text or "")
    language = detect_language(original)
    normalized = normalize_hinglish(original)

    low_norm = normalized.lower()
    casual = bool(
        re.match(r"^(hey|hi|hello|namaste|yo|haan|han)\b", low_norm)
        and re.search(r"\b(kya\s+haal|kaise\s+ho|kaisi\s+ho|sab\s+theek|what'?s\s+up|how\s+are\s+you)\b", low_norm)
    )
    if casual:
        return {
            "language": language,
            "original_text": original,
            "normalized_text": normalized,
            "matched": True,
            "is_casual": True,
            "primary_emotion": "Calmness",
            "secondary_emotion": None,
            "is_mixed": False,
            "intensity": "Low",
            "confidence": 0.85,
            "explanation": (
                "Friendly casual check-in!" if language == "english" else "Friendly casual check-in lag raha hai!"
            ),
            "suggestion": (
                "Share whatever's on your mind whenever you feel like talking."
                if language == "english"
                else "Jab mann ho toh jo chal raha hai aaram se bata sakte ho."
            ),
        }

    hit = None
    for rule in _HINGLISH_RULES:
        if re.search(rule["pattern"], low_norm, re.I):
            hit = rule
            break

    if hit is None:
        return {
            "language": language,
            "original_text": original,
            "normalized_text": normalized,
            "matched": False,
            "is_casual": False,
            "primary_emotion": None,
            "secondary_emotion": None,
            "is_mixed": False,
            "intensity": None,
            "confidence": 0.35,
            "explanation": None,
            "suggestion": None,
        }

    intensity = hit["intensity"]
    if _HINGLISH_HIGH_RE.search(low_norm) or _HINGLISH_HIGH_RE.search(original):
        intensity = "High"
    elif _HINGLISH_LOW_RE.search(low_norm) or _HINGLISH_LOW_RE.search(original):
        intensity = "Low"

    use_hl = language in ("hinglish", "hindi")
    return {
        "language": language,
        "original_text": original,
        "normalized_text": normalized,
        "matched": True,
        "is_casual": False,
        "rule_id": hit["id"],
        "primary_emotion": hit["primary"],
        "secondary_emotion": hit["secondary"],
        "is_mixed": bool(hit["mixed"]),
        "intensity": intensity,
        "confidence": 0.82 if hit["secondary"] or hit["mixed"] else 0.78,
        "explanation": hit["explanation_hinglish"] if use_hl else hit["explanation_en"],
        "suggestion": hit["suggestion_hinglish"] if use_hl else hit["suggestion_en"],
    }


# ---------------------------------------------------------------------
# 4. Warm, Relatable Hinglish & Hindi Conversational Replies
# ---------------------------------------------------------------------

def _history_mentions(history: list[dict], pattern: str) -> bool:
    for item in (history or [])[-6:]:
        if item.get("role") == "user" and re.search(pattern, normalize_hinglish(str(item.get("content", ""))), re.I):
            return True
    return False


def _extract_recent_topic_hinglish(history: list[dict]) -> tuple[str | None, str | None]:
    """Read prior turns across ANY language so language switches preserve topic memory cleanly."""
    prior_users = " ".join(
        normalize_hinglish(str(item.get("content", "")))
        for item in (history or [])[-6:]
        if item.get("role") == "user"
    ).lower()
    if not prior_users:
        return None, None
    topic_map = [
        (r"\b(exam|exams|padhai|syllabus|paper|test|ada|dsa|marks|study|studies)\b", "exams aur padhai", "पढ़ाई और परीक्षा"),
        (r"\b(job|work|office|boss|meeting|deadline|career|interview|project)\b", "kaam aur deadlines", "काम और डेडलाइन"),
        (r"\b(friend|friends|dost|partner|relationship|breakup|ladai|crush|bf|gf)\b", "dost ya relationship", "दोस्ती या रिश्ते"),
        (r"\b(family|parents|ghar|mom|dad|mother|father|sister|brother)\b", "ghar aur family expectations", "घर और परिवार की बातों"),
        (r"\b(sleep|neend|insomnia|night|raat|overthink|overthinking)\b", "raat ki overthinking aur neend", "रात की ओवरथिंकिंग और नींद"),
    ]
    for pat, hl_lbl, hi_lbl in topic_map:
        if re.search(pat, prior_users, re.I):
            return hl_lbl, hi_lbl
    return None, None


def _pick_non_repeating(candidates: list[str], history: list[dict]) -> str:
    """Avoid repeating recent assistant replies verbatim across multi-turn chats."""
    recent_asst = [
        str(m.get("content", "")).strip().lower()[:60]
        for m in (history or [])[-4:]
        if m.get("role") == "assistant"
    ]
    for cand in candidates:
        head = cand.strip().lower()[:60]
        if head not in recent_asst:
            return cand
    return candidates[-1]


def _apply_language_personality(
    reply: str,
    *,
    language: str,
    ai_personality: str = "empathetic",
    safety_level: str = "safe",
    memory_summary: str = "",
    style_hints: dict | None = None,
) -> str:
    """Ensure Hinglish/Hindi replies match user preferences, safety boundaries & concise/structured modes."""
    hints = style_hints or {}
    effective_p = hints.get("effective_personality", ai_personality)
    avoid_lists = bool(hints.get("avoid_lists"))

    if effective_p == "concise" or hints.get("concise"):
        parts = [p.strip() for p in reply.split("\n\n") if p.strip()]
        if len(parts) > 2:
            reply = f"{parts[0]}\n\n{parts[-1]}"
    elif effective_p == "structured" and not avoid_lists:
        if language == "hindi":
            reply += "\n\n**एक छोटा कदम:**\n- एक मिनट रुककर 3 गहरी साँसें लें।\n- अभी सिर्फ एक ही आसान बात चुनें जिस पर ध्यान देना हो।"
        else:
            reply += "\n\n**Next small steps:**\n- Pehle 1 minute ruk kar 3 slow breaths lo.\n- Abhi poori tension nahi, bas ek chhota manageable step pick karo."

    if safety_level == "elevated":
        if language == "hindi":
            reply += "\n\n*अगर यह भारीपन लगातार बना रहे, तो किसी भरोसेमंद व्यक्ति या काउंसलर से बात करना मददगार हो सकता है — मैं सहायता के लिए हूँ, पेशेवर सलाह की जगह लेने के लिए नहीं।*"
        else:
            reply += "\n\n*Agar yeh feelings kaafi heavy lag rahi hain, toh kisi bharosemand friend, family member, ya counselor se baat karna help kar sakta hai — main support ke liye hoon, professional care ka substitute nahi hoon.*"

    if memory_summary and memory_summary.strip() and effective_p != "concise":
        if language == "hindi":
            reply += "\n\n*(आपकी पिछली साझा की गई पसंद और संदर्भ को ध्यान में रखते हुए।)*"
        else:
            reply += "\n\n*(Tumhari pehle ki shared context aur pasand ko dhyaan mein rakh kar.)*"
    return reply


def generate_hinglish_reply(
    user_msg: str,
    *,
    language: str,
    mix_style: str = "",
    history: list[dict] | None = None,
    analysis: dict[str, Any] | None = None,
    ai_personality: str = "empathetic",
    safety_level: str = "safe",
    memory_summary: str = "",
    style_hints: dict | None = None,
    context_digest: dict[str, Any] | None = None,
    user_need: str = "empathy_and_support",
) -> str | None:
    """Generate warm, non-repetitive Hinglish or conversational Hindi replies preserving multi-turn context."""
    if language not in ("hinglish", "hindi"):
        return None
    history = history or []
    info = analysis or analyze_hinglish_context(user_msg)
    norm = info["normalized_text"]
    prior_hl, prior_hi = _extract_recent_topic_hinglish(history)
    digest = context_digest or {}
    already_suggested = " ".join(digest.get("suggestions_already_given") or []).lower()
    asked_topics = set(digest.get("questions_already_asked") or [])
    sug_feedback = digest.get("suggestion_feedback", "none")

    def finish(text: str) -> str:
        return _apply_language_personality(
            text,
            language=language,
            ai_personality=ai_personality,
            safety_level=safety_level,
            memory_summary=memory_summary,
            style_hints=style_hints,
        )

    # Conversation wrap-up / goodbye
    if info.get("rule_id") == "ending_hinglish" or user_need == "ending_conversation":
        if language == "hindi":
            return "ध्यान रखिए अपना! जब भी बात करने का मन करे, मैं यहीं हूँ।"
        return "Bilkul yaar, take care! Jab bhi mann kare baat karne ya check-in karne aa jaana."

    # Adaptive response if user says earlier suggestion didn't help
    if sug_feedback == "not_helpful":
        if language == "hindi":
            return finish("बिल्कुल ठीक है — अगर पहले वाला तरीका अभी काम नहीं आ रहा है तो उस पर दबाव डालने की ज़रूरत नहीं।\n\nक्या आप चाहेंगे कि अभी बिना किसी तकनीक के सिर्फ़ आपकी बात सुनूँ, या कोई बिल्कुल अलग रास्ता देखें?")
        return finish(
            "Thank you yaar honestly batane ke liye — agar pehle wala idea abhi kaam nahi aa raha, toh usko bilkul force nahi karte.\n\n"
            "Tumhe abhi kya zyada comfortable lagega — bas bina kisi suggestion ke baat sunoon, ya ekdum alag, lighter tareeka try karein?"
        )

    # Hindi (Devanagari) warm conversational replies (never stiff/formal textbook Hindi)
    if language == "hindi":
        if info.get("is_casual"):
            return finish("नमस्ते! मैं ठीक हूँ, धन्यवाद पूछने के लिए। आज आपका दिन कैसा चल रहा है?")
        p = info.get("primary_emotion")
        rid = info.get("rule_id")
        if rid == "grief_hinglish":
            return finish(
                "मुझे बहुत दुख है कि आप इस दर्द से गुज़र रहे हैं। किसी अपने को खोने का ग़म बहुत भारी होता है — इसमें जल्दी ठीक होने या सकारात्मक दिखने का कोई दबाव नहीं।\n\n"
                "मैं बिना किसी जल्दी के आपकी बात सुनने के लिए यहाँ हूँ। अगर चाहें तो उनके बारे में या आज मन में जो चल रहा है वह साझा कर सकते हैं।"
            )
        if rid == "confused_life" or p == "Confusion":
            ctx_bit = f"खासकर {prior_hi} की वजह से " if prior_hi else ""
            cands = [
                f"{ctx_bit}जब कुछ समझ नहीं आता और दिमाग में बार-बार उलझन चलती है, तो बहुत चिड़चिड़ाहट और थकान लग सकती है।\n\nआपको सबसे पहले कब से ऐसा लग रहा है? क्या हाल ही में कोई ऐसी बात हुई जिससे सब और उलझा हुआ लगने लगा?",
                "एक साथ बहुत सारी बातें मन में घूमने पर किसी एक नतीजे पर पहुँचना मुश्किल हो जाता है।\n\nअगर ठीक लगे तो बताइए — अभी सबसे ज़्यादा उलझन किस हिस्से को लेकर लग रही है?",
            ]
            return finish(_pick_non_repeating(cands, history))
        if p == "Loneliness":
            cands = [
                "यह सुनकर सच में भारी लग रहा है कि आप खुद को इतना अकेला महसूस कर रहे हैं। जब लगता है कि कोई अपने दिल की बात नहीं समझ रहा, तो हर दिन थोड़ा कठिन लगता है।\n\nअगर ठीक लगे तो बताइए, क्या हाल ही में किसी खास बात से ऐसा महसूस हुआ या कुछ समय से मन ऐसे ही उदास है?",
                "अकेले सब कुछ सँभालते रहना अंदर से बहुत थका सकता है। यहाँ आप बिना किसी हिचकिचाहट के अपनी बात कह सकते हैं — अभी सबसे ज़्यादा किस बात का अकेलापन खल रहा है?",
            ]
            return finish(_pick_non_repeating(cands, history))
        if p == "Overthinking":
            if "journal" in already_suggested or "लिख" in already_suggested:
                return finish("जब विचार फिर भी लौटते हैं तो मन थक जाता है। क्या अभी किसी एक खास डर या अनिश्चितता पर बात करना मददगार रहेगा?")
            return finish(
                "जब दिमाग में विचार लगातार घूमते रहते हैं तो आराम मिलना बहुत मुश्किल हो जाता है।\n\n"
                "अभी जो बात बार-बार मन में आ रही है, उसे एक छोटे वाक्य में लिखकर देखें — क्या सबसे ज़्यादा परेशान कर रहा है?"
            )
        if p == "Sadness":
            cands = [
                "समझ सकता हूँ, आज मन काफी भारी लग रहा होगा। हर वक्त ठीक दिखने का दबाव रखना ज़रूरी नहीं है।\n\nअगर चाहें तो थोड़ा खुलकर बता सकते हैं कि किस बात का असर सबसे ज़्यादा पड़ रहा है?",
                "जब मन उदास होता है तो छोटी-छोटी चीज़ें भी बोझ लगती हैं। क्या आप बस मन हल्का करना चाहते हैं या किसी एक बात पर मिलकर सोचें?",
            ]
            return finish(_pick_non_repeating(cands, history))
        if p in ("Stress", "Anxiety", "Academic Stress"):
            ctx_bit = f"{prior_hi} को लेकर " if prior_hi else ""
            if "breath" in already_suggested:
                return finish(f"{ctx_bit}दबाव काफी लगातार लग रहा है। अभी सबसे ज़रूरी क्या लग रहा है — बस मन की बात रखना या किसी एक हिस्से का छोटा सा प्लान बनाना?")
            cands = [
                f"{ctx_bit}जब चिंता या तनाव बढ़ जाता है तो मन को शांत रखना मुश्किल हो जाता है। पहले एक धीमी साँस लें — सब कुछ अभी इसी पल ठीक करना ज़रूरी नहीं है।\n\nअभी सबसे ज़्यादा किस बात की चिंता सता रही है?",
                "इतना दबाव साथ लेकर चलना वाकई थकाने वाला हो सकता है। आज किस एक हिस्से ने सबसे ज़्यादा तनाव बढ़ाया है?",
            ]
            return finish(_pick_non_repeating(cands, history))
        if p == "Anger":
            return finish(
                "आपका गुस्सा और झुंझलाहट समझी जा सकती है — जब कई बातें अंदर जमा होती हैं तो ऐसा लगना स्वाभाविक है।\n\n"
                "अभी किस बात ने सबसे ज़्यादा परेशान किया? आराम से खुलकर बता सकते हैं।"
            )
        if p == "Emotional Exhaustion":
            return finish(
                "लगातार कोशिश करते-करते अंदर से पूरी तरह थक जाना बहुत भारी हो सकता है। हर वक्त मज़बूत बने रहने की ज़रूरत नहीं है।\n\n"
                "क्या हाल के दिनों में आपको थोड़ा भी आराम मिल पाया है, या दिमाग लगातार व्यस्त रहा है?"
            )
        if p == "Happiness":
            return finish(
                "यह सुनकर बहुत अच्छा लगा कि आपको आज थोड़ा हल्का और खुश महसूस हो रहा है!\n\n"
                "आज ऐसा क्या खास हुआ जिससे आपका मन बेहतर रहा?"
            )
        return finish(
            "शुक्रिया यह साझा करने के लिए। मैं बिना किसी जजमेंट के आपकी बात सुनने के लिए यहाँ हूँ।\n\n"
            "अगर ठीक लगे तो थोड़ा और बताइए, आज आपके मन में सबसे ज़्यादा क्या चल रहा है?"
        )

    # Casual Hinglish
    if info.get("is_casual"):
        return finish(
            _pick_non_repeating(
                [
                    "Hey! Main bilkul theek hoon, yaar. Tum batao, aaj ka din kaisa chal raha hai?",
                    "Hello yaar! Main yahin hoon — aaj mann kaisa feel kar raha hai?",
                ],
                history,
            )
        )

    # Grief in Hinglish (never rush positive thinking)
    if info.get("rule_id") == "grief_hinglish":
        return finish(
            "Yaar, yeh sunkar dil se bura laga — kisi apne ko khone ka dard bahut gehra aur exhausting hota hai. "
            "Tumhe bilkul bhi jaldi theek lagne ya positive dikhne ka pressure lene ki zaroorat nahi hai.\n\n"
            "Main yahin aaram se sunne ke liye hoon. Agar share karna comfortable lage toh unke baare mein ya aaj jo feel ho raha hai bata sakte ho."
        )

    # Multi-turn Hinglish exam/fear/focus continuity
    exam_in_hist = _history_mentions(history, r"\b(exam|exams|padhai|test|paper)\b")
    fear_in_hist = _history_mentions(history, r"\b(fail|fear|darr|tension)\b")

    if re.search(r"\b(padhne|focus|concentrat\w*)\b", norm) and (exam_in_hist or fear_in_hist):
        asst_lower = " ".join(
            str(m.get("content", "")).lower()
            for m in (history or [])
            if m.get("role") == "assistant"
        )
        if re.search(r"20[-\s]?min", asst_lower):
            return finish(
                "Samajh raha hoon — jab pressure high hota hai toh baithne ke baad bhi mind divert ho jata hai.\n\n"
                "Abhi books ke saath struggle karne ke bajay, bas yeh dekho: phone 15 minute doosre room mein rakh kar sirf previous notes glance kar sakte ho, ya pehle 5 minute walk leke reset karna behtar rahega?"
            )
        return finish(
            "Exam ka fear aur focus issue dono ek saath chal rahe hain — aur jab pressure zyada hota hai toh "
            "mind baar-baar bhatakta hai.\n\n"
            "Chalo abhi 20 minutes ka ek small study target set karte hain — phone side mein rakho aur bas ek chhota topic dekho. "
            "Konsa topic sabse easy lag raha hai abhi start karne ke liye?"
        )
    if re.search(r"\b(fail\s+hone\s+ka\s+(fear|darr)|fail\s+ho\s+jaunga|fail\s+ho\s+jaungi)\b", norm):
        return finish(
            "Samajh raha hoon. Fail hone ka fear kaafi pressure create kar sakta hai, aur phir padhne ka mann bhi nahi karta.\n\n"
            "Abhi poora result imagine karne ke bajay bas ek chhote step pe focus karein — kya sabse zyada mushkil lag raha hai is topic mein?"
        )

    rule_id = info.get("rule_id")
    # Exact combined exam + confusion prompt ("Yaar mujhe samajh nahi aa raha main kya karu, exams ka bahut tension hai.")
    if re.search(r"\b(exam|exams|padhai|paper)\b", norm) and re.search(r"\b(samajh\s+nahi|kya\s+karu|tension|pressure)\b", norm):
        from multilingual_ml.hinglish_normalizer import extract_user_name

        name = extract_user_name(user_msg)
        greeting = f"Hey {name}, yaar " if name else "Yaar, "
        return finish(
            f"{greeting}exams ka pressure kabhi-kabhi kaafi overwhelming ho jata hai, especially jab samajh nahi aata ki start kahan se karein.\n\n"
            "Sabse zyada tension syllabus complete karne ka hai ya exam mein perform karne ka? Hum ek-ek karke figure out kar sakte hain."
        )

    if rule_id == "neg_depressed_tired":
        return finish(
            "Achha, clear karne ke liye thank you — har thakaan ya low energy ka matlab depression nahi hota. "
            "Lag raha hai kaafi mehnat ya stress ki wajah se body aur mind dono break maang rahe hain.\n\n"
            "Aaj kya ek cheez hai jo tum thodi der ke liye side mein rakh sakte ho aur rest kar sakte ho?"
        )
    if rule_id == "strong_outside_broken_inside":
        if "important nahi" in norm:
            return finish(
                "Yeh feeling kaafi hurt kar sakti hai. Kabhi-kabhi jab humein support ya attention nahi milta, "
                "toh aisa lagne lagta hai ki hum matter hi nahi karte. Lekin tumhari importance sirf doosron ke behaviour se decide nahi hoti.\n\n"
                "Kya aaj kisi ke behaviour ki wajah se tumhe aisa feel hua?"
            )
        return finish(
            "Yeh kaafi heavy lag raha hoga, yaar. Jab sab log tumhe strong maante hain, toh andar ka dard bolna aur bhi mushkil ho jata hai.\n\n"
            "Agar tum comfortable ho toh batao — pichhle kuch dinon mein kya sabse zyada heavy laga hai?"
        )
    if rule_id == "neg_khush":
        return finish(
            "Samajh sakta hoon — bahar se sab theek dikh raha ho, phir bhi andar se khali ya dull lagna kaafi confusing aur heavy hota hai.\n\n"
            "Aisa kab se feel ho raha hai, ya koi specific cheez change hui hai?"
        )
    if rule_id == "better_still_sad":
        return finish(
            "Achha laga sunkar ki abhi pehle se thoda better feel ho raha hai — aur saath mein thodi sadness bachi rehna bhi bilkul normal hai. "
            "Healing ekdum switch off ki tarah nahi hoti.\n\n"
            "Aaj kis cheez se tumhe thoda halka feel hua?"
        )
    if rule_id == "happy_and_nervous":
        return finish(
            "Yeh kaafi relatable hai! Khushi aur nervousness dono ek saath reh sakti hain — khaaskar jab koi nayi ya important cheez saamne ho.\n\n"
            "Kis part ki excitement zyada hai, aur kis cheez se thoda nervous feel ho raha hai?"
        )
    if rule_id == "overthinking_loop":
        return finish(
            _pick_non_repeating(
                [
                    "Samajh raha hoon, jab thoughts baar-baar repeat hote hain toh mind ko rest milna difficult ho jata hai.\n\n"
                    "Ek cheez try karte hain: jo thought baar-baar aa raha hai, usko ek sentence mein likho. Phir hum dekhte hain ki usmein kya tumhare control mein hai aur kya nahi.",
                    "Raat ko jab sab shant hota hai tabhi overthinking sabse tez chalne lagti hai.\n\n"
                    "Abhi dimaag mein kaunsi baat sabse zyada ghoom rahi hai?",
                ],
                history,
            )
        )
    if rule_id == "lonely_no_talk":
        return finish(
            "Kaafi heavy lag raha hoga jab kisi se baat karne ka mann bhi na ho aur akela bhi feel ho raha ho.\n\n"
            "Tumhe zabardasti kisi kaam ya productivity mein lagne ki zaroorat nahi hai — agar tum comfortable ho, "
            "toh bas itna batao ki yeh feeling kab se chal rahi hai?"
        )
    if rule_id == "exam_tension_excited_mixed":
        return finish(
            "Bilkul relatable hai yaar — exams ke time tension aur excitement dono ek saath reh sakti hain, "
            "khaaskar jab tumne mehnat ki ho ya aage kuch naya hone wala ho.\n\n"
            "Kis part ki excitement zyada hai, aur exams ko lekar sabse zyada tension kis baat ki hai?"
        )
    if rule_id == "exam_anxiety":
        from multilingual_ml.hinglish_normalizer import extract_user_name

        name = extract_user_name(user_msg)
        greeting = f"Hey {name}, yaar " if name else "Yaar, "
        if "subject" in asked_topics:
            return finish(
                f"{greeting}exam ka load kaafi heavy lag raha hai.\n\n"
                "Chaho toh batao abhi sabse zyada kis cheez ki help chahiye — ek chhota revision plan banayein ya bas tension halka karein?"
            )
        return finish(
            f"{greeting}exams ke time itna pressure feel hona understandable hai. "
            "Jab padhai aur marks ki tension ek saath hoti hai toh mind bhi kaafi overwhelmed ho jata hai.\n\n"
            "Batao, tumhe sabse zyada tension kis baat ki ho rahi hai — syllabus complete nahi hua, "
            "exams difficult lag rahe hain, ya marks ko lekar pressure hai? Hum aaram se figure out kar sakte hain."
        )
    if rule_id == "empty_inside_hinglish":
        return finish(
            "Samajh sakta hoon yaar — jab andar se khali ya dull lagta hai toh kisi bhi cheez ko karne ka mann nahi karta, "
            "aur yeh kaafi heavy feel hota hai.\n\n"
            "Aaj apne upar pressure mat daalo. Kya yeh feeling achanak aayi hai ya kuch dino se dheere-dheere chal rahi thi?"
        )
    if rule_id == "dimag_kharab_hinglish":
        return finish(
            "Yaar, lag raha hai abhi kaafi frustration aur overload chal raha hai — jab dimag thak jata hai toh "
            "har chhoti baat bhi badi lagti hai. Itna frustrated feel hona bilkul samajh aata hai.\n\n"
            "Batao, kya kuch specific hua jis wajah se aisa laga, ya kaafi time se pressure jama ho raha tha?"
        )
    if rule_id == "tired_of_everything":
        return finish(
            "Yaar, sunke lag raha hai kaafi exhausting chal raha hai abhi — jab sab kuch ek saath sar pe aa jaye toh aisa feel hona natural hai.\n\n"
            "Thoda dheere-dheere handle karte hain. Sabse zyada energy kaunsi cheez drain kar rahi hai?"
        )
    if rule_id == "confused_life":
        if prior_hl:
            return finish(
                f"Haan yaar, jab {prior_hl} ki wajah se baar-baar confusion hoti hai aur kuch clear nahi lagta, toh kaafi frustrating lag sakta hai.\n\n"
                "Abhi sab ek saath solve karne ke bajay, bas yeh batao — ismein kaunsa ek point sabse zyada stuck feel ho raha hai?"
            )
        if mix_style == "roman_hindi":
            cands = [
                "Yaar, jab kuch samajh nahi aata aur baar-baar uljhan hoti hai, toh kaafi bhaari aur thaka dene wala lag sakta hai. Tumhe sabse pehle kab se aisa feel ho raha hai, ya recently koi baat hui jiski wajah se sab aur mushkil lagne laga?",
                "Jab bahut saari baatein ek saath chal rahi hoti hain toh mind bilkul jam sa ho jata hai. Agar share karne ka mann ho, toh abhi kis cheez ki sabse zyada tension lag rahi hai?",
            ]
        else:
            cands = [
                "Yaar, jab kuch samajh nahi aata aur baar-baar confusion hoti hai, toh kaafi frustrating lag sakta hai. Tumhe sabse pehle kab se aisa feel ho raha hai? Kya recently kuch hua jiski wajah se cheezein aur difficult lagne lagi hain?",
                "Main samajh sakta hoon yaar — jab mind clear na ho aur decision lena mushkil lage toh kaafi stuck feel hota hai. Abhi sabse zyada confusion kis cheez ko lekar ho rahi hai — studies, kaam, ya kuch personal?",
            ]
        return finish(_pick_non_repeating(cands, history))
    if rule_id == "work_family_pressure":
        return finish(
            "Yaar, ghar, relationships, ya kaam ka pressure jab ek saath padta hai toh mann aur dimaag dono kaafi heavy ho jaate hain.\n\n"
            "Kya abhi koi recent situation hui hai jis wajah se yeh baat zyada hurt ya bother kar rahi hai?"
        )
    if rule_id == "low_mood_hinglish":
        return finish(
            _pick_non_repeating(
                [
                    "Arey, kya hua yaar? Lag raha hai aaj ka din kaafi heavy raha.\n\nAgar tum comfortable ho toh batao, kya kuch specific hua ya bas overall mood off hai?",
                    "Mann udaas hona aur bina clear reason ke low feel karna kaafi draining ho sakta hai yaar.\n\nAaj kisi ek baat ne hurt kiya, ya pichle kuch dino se hi aisa lag raha hai?",
                ],
                history,
            )
        )
    if rule_id == "stressed_hinglish":
        ctx_line = f" ({prior_hl} ko lekar)" if prior_hl else ""
        return finish(
            _pick_non_repeating(
                [
                    f"Samajh sakta hoon yaar, jab stress{ctx_line} zyada hota hai toh dimaag sab taraf bhaagta hai.\n\nEk chhota sa pause leke baat karte hain — sabse zyada tension abhi kis cheez ki hai?",
                    "Itna pressure akela carry karna aasan nahi hota yaar. Abhi kis ek cheez se sabse zyada tension badh rahi hai?",
                ],
                history,
            )
        )
    if rule_id == "bilkul_khush":
        return finish(
            "Arey wah, yeh sunke achha laga! Khushi wale moments ko notice karna bhi zaroori hota hai.\n\n"
            "Aaj kya achha hua jis wajah se itna positive feel ho raha hai?"
        )
    if rule_id == "anger_hinglish":
        # Acknowledge anger deeply first before offering coping ideas (Requirement 6)
        return finish(
            "Tumhara gussa aur irritation bilkul understandable hai yaar — jab cheezein fair na lagein ya baat andar jama ho jaye toh frustration hona natural hai.\n\n"
            "Pehle aaram se batao, kya kuch specific hua abhi, ya thoda-thoda karke frustration badh rahi thi?"
        )

    # Contextual Hinglish fallback matching prior topic if available, otherwise genuine natural Hinglish inquiry
    if prior_hl:
        return finish(
            f"Haan yaar, main sun raha hoon — jo {prior_hl} ki baat pehle chal rahi thi, lagta hai usi ka load abhi bhi mann par hai.\n\n"
            "Tum is baare mein sabse pehle kya clear karna ya halka karna chahoge?"
        )
    return finish(
        _pick_non_repeating(
            [
                "Achha, batao yaar — main dhyan se sun raha hoon. Jo bhi mann mein chal raha hai bina kisi pressure ke share kar sakte ho.\n\nAbhi sabse zyada kya pareshan kar raha hai?",
                "Main yahin hoon yaar aur tumhari baat samajhna chahta hoon. Thoda aur detail mein bataoge ki abhi kis wajah se itna heavy ya confused feel ho raha hai?",
            ],
            history,
        )
    )
