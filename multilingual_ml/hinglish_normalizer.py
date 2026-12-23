"""Context-preserving Hinglish, Roman Hindi, Hindi (Devanagari) & English normalizer.

Design goals:
- NEVER mutates or discards the user's original message (keep raw text for chatbot & logs).
- Maps real Indian chat spelling variations (bhot/bhut/bht -> bahut, parashan/preshan -> pareshan,
  kr -> kar, nhi -> nahi, rha -> raha, gya -> gaya, h -> hai, kyoki -> kyunki, etc.).
- Preserves negations, slang, emojis, meaningful punctuation (! / ?), and emotional contrast words.
- Detects fine-grained language (`english` | `hindi` | `roman_hindi` | `hinglish` | `mixed_script`)
  and script (`latin` | `devanagari` | `mixed`).
"""

from __future__ import annotations

import re
from typing import Any

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

# Comprehensive Indian Roman-Hindi / Hinglish chat spelling & typo normalization map
SPELLING_VARIANTS: dict[str, str] = {
    # Intensifiers & modifiers
    "bhot": "bahut", "bhut": "bahut", "bht": "bahut", "bahot": "bahut", "boht": "bahut", "bohot": "bahut",
    "bhoot": "bahut", "baut": "bahut", "jyada": "zyada", "jada": "zyada", "zyda": "zyada", "kafi": "kaafi",
    "thda": "thoda", "thodasa": "thoda sa", "bilkl": "bilkul", "blkl": "bilkul", "ekdm": "ekdum",
    # Negations (NEVER dropped)
    "nhi": "nahi", "ni": "nahi", "nhee": "nahi", "nh": "nahi", "nahin": "nahi", "nai": "nahi", "naa": "na",
    # Distress / emotional spelling variations
    "parashan": "pareshan", "preshan": "pareshan", "prashan": "pareshan", "pareshani": "pareshan",
    "pareshn": "pareshan", "pershan": "pareshan", "udaas": "udas", "udass": "udas", "udash": "udas",
    "dkhi": "dukhi", "dukhi": "dukhi", "ghbrahat": "ghabrahat", "gabhrat": "ghabrahat",
    "bechain": "bechaini", "bchain": "bechaini", "tntn": "tension", "tensn": "tension", "tnsn": "tension",
    "tnshn": "tension", "strss": "stress", "stres": "stress", "anxity": "anxiety", "anx": "anxiety",
    "anxius": "anxious", "depresd": "depressed", "deprsd": "depressed", "deprsn": "depression",
    "lonley": "lonely", "lonly": "lonely", "akla": "akela", "akli": "akeli", "akelapn": "akelapan",
    "exhsted": "exhausted", "exstd": "exhausted", "tiredness": "tired", "overthnk": "overthink",
    "overthnking": "overthinking", "bekar": "bekaar", "bkaar": "bekaar", "gusa": "gussa", "gssa": "gussa",
    "narz": "naraz", "nraz": "naraz", "shrm": "sharm", "khali": "khali", "khalli": "khali",
    "kush": "khush", "kushi": "khushi", "khushh": "khush", "sukun": "sukoon", "skoon": "sukoon",
    # Pronouns, verbs, connectors
    "mai": "main", "me": "me", "mn": "mann", "mjhe": "mujhe", "mje": "mujhe", "mujh": "mujhe",
    "mra": "mera", "mre": "mere", "mri": "meri", "tm": "tum", "tmhe": "tumhe",
    "kr": "kar", "krta": "karta", "krti": "karti", "krte": "karte", "krna": "karna", "krne": "karne",
    "kru": "karu", "karoon": "karu", "karun": "karu", "wjh": "wajah", "wjah": "wajah", "uljan": "uljhan",
    "kya": "kya", "ky": "kya", "kyoki": "kyunki", "kyuki": "kyunki", "qki": "kyunki", "kyun": "kyun",
    "kch": "kuch", "kuchh": "kuch", "smjh": "samajh", "smj": "samajh", "smjhta": "samajhta",
    "smjhti": "samajhti", "rha": "raha", "rhi": "rahi", "rhe": "rahe", "gya": "gaya", "gyi": "gayi",
    "gye": "gaye", "ho": "ho", "hoon": "hu", "huu": "hu", "hun": "hu", "hna": "hai na",
    "thk": "theek", "thik": "theek", "tk": "theek", "accha": "achha", "acha": "achha", "achaa": "achha",
    "bura": "bura", "bra": "bura", "dimag": "dimag", "dimaag": "dimag", "dmg": "dimag",
    "yr": "yaar", "yrr": "yaar", "yar": "yaar", "bhi": "bhi", "bh": "bhi", "bhy": "bhi",
    "toh": "toh", "abhi": "abhi", "ab": "ab", "lkn": "lekin", "bt": "but", "cz": "because",
    "bcoz": "because", "plz": "please", "pls": "please", "wht": "what", "hv": "have",
    "exm": "exam", "exms": "exams", "xm": "exam", "xms": "exams", "ppr": "paper", "pdhai": "padhai",
    "pdhne": "padhne", "pdh": "padh", "kash": "kaash", "shkriya": "shukriya", "thnx": "thanks",
    "thx": "thanks", "ty": "thanks", "chl": "chal", "chla": "chala", "chli": "chali",
    "lga": "laga", "lgi": "lagi", "lgta": "lagta", "lgti": "lagti", "lg": "lag", "khrb": "kharab",
    "khrab": "kharab", "kharb": "kharab", "fkr": "fikar", "frk": "farak", "fark": "farak",
    "apn": "apne", "dostn": "doston", "dst": "dost", "nind": "neend", "raat": "raat", "rat": "raat",
    "kal": "kal", "kl": "kal", "aaj": "aaj", "aj": "aaj", "din": "din", "dn": "din", "sab": "sab",
    "sb": "sab", "koi": "koi", "kisi": "kisi", "ksi": "kisi", "wala": "wala", "wli": "wali",
    "phir": "phir", "fir": "phir", "andar": "andar", "andr": "andar", "bahar": "bahar", "bhr": "bahar",
    "zindgi": "zindagi", "jindagi": "zindagi", "zindagi": "zindagi", "nuksan": "nuksaan",
}

ROMAN_HINDI_VOCAB = {
    "mujhe", "mujhko", "mera", "mere", "meri", "main", "mein", "nahi", "hu", "hai", "hain",
    "raha", "rahi", "rahe", "hota", "hoti", "bahut", "thoda", "thodi", "bilkul", "yaar", "mann",
    "kuch", "samajh", "gaya", "gayi", "gaye", "karta", "karti", "karna", "karne", "karu", "karo",
    "andar", "lekin", "phir", "bhi", "sab", "theek", "bura", "din", "kya", "haal", "kal", "kaise",
    "kaisi", "kaisa", "kaafi", "zyada", "thak", "thaka", "thaki", "akela", "akeli", "akelapan",
    "udas", "khush", "dukh", "dukhi", "darr", "dar", "chinta", "pareshan", "gussa", "bata", "batao",
    "aaj", "abhi", "zindagi", "jeene", "jeena", "toot", "saha", "kaash", "kisi", "aur", "chahiye",
    "chahta", "chahti", "lagta", "lagti", "lagne", "laga", "lagi", "lag", "kar", "hoga", "hogi",
    "hua", "hui", "hue", "apne", "aap", "khud", "baat", "padhne", "padhai", "neend", "dost",
    "doston", "ghar", "behtar", "achha", "bhai", "chalo", "sun", "suno", "bas", "mat", "kyunki",
    "kyun", "chal", "khali", "dimag", "kharab", "ghabrahat", "bechaini", "sukoon", "bekaar", "sharm",
    "shukriya", "pyaar", "naraz", "jalan", "farak", "nuksaan", "marna", "dil", "apnapan", "shanti",
    "halka", "bojh", "wajah", "uljhan", "saath", "toh", "jab", "tab", "rehta", "rehti", "rehte",
    "deta", "deti", "sakta", "sakti", "sakte", "paata", "paati",
}

# English homographs in Latin script that must not alone force English -> Hinglish classification
_AMBIGUOUS_HINDI_HOMOGRAPHS = {"main", "man", "par", "din", "dar", "ko", "me", "to", "is", "in", "or", "kar", "aap", "aur"}

# Pure English stopwords/content words used to distinguish Roman Hindi vs code-mixed Hinglish
COMMON_ENGLISH_MARKERS = {
    "i", "am", "is", "are", "was", "were", "the", "and", "but", "not", "very", "feel", "feeling",
    "today", "tomorrow", "yesterday", "stressed", "stress", "anxious", "anxiety", "sad", "happy",
    "excited", "tired", "exhausted", "lonely", "angry", "scared", "worried", "depressed", "empty",
    "life", "exam", "exams", "work", "college", "job", "office", "friends", "family", "tension",
    "because", "just", "really", "always", "never", "still", "better", "nothing", "everything",
    "everyone", "nobody", "name", "low", "mood", "off", "mind", "brain", "focus", "mental",
    "mentally", "emotionally", "overthinking", "overthink", "nervous", "motivation", "confident",
    "proud", "grateful", "thankful", "peaceful", "calm", "relieved", "guilt", "regret", "envy",
    "confused", "confusing", "frustrating", "frustrated", "help", "what", "how", "why", "with", "about",
}


def detect_script(text: str) -> str:
    """Detect script: 'devanagari', 'latin', or 'mixed'."""
    raw = str(text or "")
    has_deva = bool(_DEVANAGARI_RE.search(raw))
    has_latin = bool(_LATIN_RE.search(raw))
    if has_deva and has_latin:
        return "mixed"
    if has_deva:
        return "devanagari"
    return "latin"


def detect_language_detailed(text: str) -> dict[str, Any]:
    """Return fine-grained language, chat_language, script, and mix_style without mutating input."""
    raw = str(text or "").strip()
    if not raw:
        return {
            "language": "english",
            "chat_language": "english",
            "script": "latin",
            "mix_style": "pure_english",
            "latin_ratio": 1.0,
            "devanagari_ratio": 0.0,
        }

    deva = len(_DEVANAGARI_RE.findall(raw))
    latin = len(_LATIN_RE.findall(raw))
    total = max(deva + latin, 1)
    script = detect_script(raw)

    if script == "devanagari":
        return {
            "language": "hindi",
            "chat_language": "hindi",
            "script": "devanagari",
            "mix_style": "hindi_devanagari",
            "latin_ratio": 0.0,
            "devanagari_ratio": 1.0,
        }
    if script == "mixed":
        chat_lang = "hindi" if deva >= latin * 0.4 else "hinglish"
        mix_style = "hindi_devanagari" if chat_lang == "hindi" else "hinglish_mixed_script"
        return {
            "language": "mixed_script",
            "chat_language": chat_lang,
            "script": "mixed",
            "mix_style": mix_style,
            "latin_ratio": round(latin / total, 3),
            "devanagari_ratio": round(deva / total, 3),
        }

    # Latin script: normalize spelling variations ONLY on a disposable copy
    norm = normalize_hinglish_text(raw)
    toks = re.findall(r"[a-z']+", norm)
    unambiguous_hi = [t for t in toks if t in ROMAN_HINDI_VOCAB and t not in _AMBIGUOUS_HINDI_HOMOGRAPHS]
    hi_hits = sum(1 for t in toks if t in ROMAN_HINDI_VOCAB)
    en_hits = sum(1 for t in toks if t in COMMON_ENGLISH_MARKERS and t not in ROMAN_HINDI_VOCAB)

    is_hinglish = bool(len(unambiguous_hi) >= 1 or hi_hits >= 2)
    if not is_hinglish:
        lang = "english"
        chat_lang = "english"
        mix_style = "pure_english"
    elif hi_hits >= 3 and en_hits == 0:
        lang = "roman_hindi"
        chat_lang = "hinglish"
        mix_style = "roman_hindi"
    elif hi_hits > en_hits * 2:
        lang = "hinglish"
        chat_lang = "hinglish"
        mix_style = "hinglish_hindi_heavy"
    elif hi_hits >= en_hits:
        lang = "hinglish"
        chat_lang = "hinglish"
        mix_style = "hinglish_balanced"
    else:
        lang = "hinglish"
        chat_lang = "hinglish"
        mix_style = "hinglish_english_lean"

    return {
        "language": lang,
        "chat_language": chat_lang,
        "script": "latin",
        "mix_style": mix_style,
        "latin_ratio": round(latin / total, 3),
        "devanagari_ratio": round(deva / total, 3),
    }


def normalize_hinglish_text(text: str) -> str:
    """Return a clean normalized copy preserving negations, emojis, slang & meaningful punctuation.

    Original text is NEVER modified.
    """
    raw = str(text or "").strip().lower()
    if not raw:
        return ""

    # Gently collapse stretched letters ("yyaaaarr" -> "yaar", "noooo" -> "noo")
    cleaned = re.sub(r"([a-z])\1{2,}", r"\1\1", raw)
    # Replace standalone "h" (Indian chat shorthand for "hai")
    cleaned = re.sub(r"\bh\b", "hai", cleaned)

    tokens = re.findall(r"[\w'\u0900-\u097F]+|[^\w\s\u0900-\u097F]", cleaned)
    out: list[str] = []
    for i, tok in enumerate(tokens):
        window = set(tokens[max(0, i - 3) : min(len(tokens), i + 4)])
        # Context-sensitive "man" -> "mann" (heart/mind) vs English "man"
        if tok == "man":
            if window & {"nahi", "nhi", "krta", "karta", "karti", "hai", "mera", "mere", "jeene", "udaas", "udas", "khali", "halka"}:
                out.append("mann")
            else:
                out.append("man")
            continue
        # Context-sensitive "or" -> "aur" inside Hinglish sentences
        if tok == "or":
            if window & {"mera", "meri", "main", "mai", "bahut", "bhot", "bhut", "pareshan", "parashan", "nhi", "nahi", "hu", "hoon", "hai"}:
                out.append("aur")
            else:
                out.append("or")
            continue
        # Context-sensitive "kar" / "kr" already mapped
        out.append(SPELLING_VARIANTS.get(tok, tok))

    joined = " ".join(out)
    joined = re.sub(r"\s+([,.!?;:])", r"\1", joined)
    return joined.strip()


def extract_user_name(text: str) -> str | None:
    """Safely extract a first name when a user introduces themselves (e.g. 'mera name jatin hai')."""
    raw = str(text or "").strip()
    patterns = [
        r"\b(?:mera\s+(?:name|naam)|my\s+name\s+is|i\s+am|i'?m)\s+([A-Za-z]{2,18})\b",
        r"मेरा\s+नाम\s+([\u0900-\u097F]{2,18})\b",
    ]
    blocked = {
        "very", "so", "really", "feeling", "feel", "not", "just", "feeling", "sad", "happy",
        "tired", "stressed", "anxious", "exhausted", "lonely", "fine", "good", "okay", "ok",
        "bahut", "bhot", "bhut", "thoda", "main", "mai", "bilkul", "going", "trying", "here",
        "from", "back", "lost", "done", "scared", "worried", "angry", "confused", "numb",
    }
    for pat in patterns:
        m = re.search(pat, raw, re.I)
        if m:
            candidate = m.group(1)
            if candidate.lower() not in blocked:
                return candidate.capitalize()
    return None
