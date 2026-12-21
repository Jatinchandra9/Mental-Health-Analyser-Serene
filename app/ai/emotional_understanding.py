"""Comprehensive contextual emotional understanding, mixed-emotion detection,
life-situation awareness, and plain-language mental well-being education.

Works entirely locally/offline and complements the existing ML classifiers and
optional local LLM without exposing technical model terminology to users.
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------
# 1. Broad human emotion taxonomy (Positive, Negative, Neutral/Complex)
# ---------------------------------------------------------------------

POSITIVE_EMOTIONS: dict[str, tuple[str, ...]] = {
    "Happiness": ("happy", "glad", "cheerful", "joyful", "delighted", "खुश", "khush"),
    "Joy": ("joy", "elated", "thrilled", "bliss", "laughing", "laughed", "smiling"),
    "Excitement": ("excited", "exciting", "thrilled", "can't wait", "looking forward", "pumped"),
    "Love": ("love", "in love", "loving", "deeply care", "adore"),
    "Affection": ("affection", "warmth", "fond", "caring", "tender", "cherish"),
    "Gratitude": ("grateful", "thankful", "appreciate", "appreciative", "blessed", "आभारी"),
    "Hope": ("hope", "hopeful", "optimistic", "brighter", "things can get better"),
    "Pride": ("proud", "accomplished", "achieved", "achievement", "nailed it"),
    "Confidence": ("confident", "capable", "sure of myself", "believe in myself", "ready for this"),
    "Satisfaction": ("satisfied", "fulfilling", "fulfilled", "rewarding"),
    "Relief": ("relieved", "relief", "weight off", "finally over", "breathe easy"),
    "Peace": ("peace", "peaceful", "serene", "tranquil", "at peace", "शांत", "shant"),
    "Calmness": ("calm", "calmer", "grounded", "steady", "relaxed", "chill", "composed"),
    "Motivation": ("motivated", "driven", "energized", "ready to try", "determined", "inspired"),
    "Inspiration": ("inspired", "inspiring", "creative spark", "motivated by"),
    "Curiosity": ("curious", "wondering", "interested", "intrigued", "want to learn"),
    "Trust": ("trust", "trusted", "safe with", "depend on", "supported by"),
    "Belonging": ("belong", "belonging", "included", "part of", "accepted", "seen and heard"),
    "Contentment": ("content", "contentment", "okay with things", "at ease"),
}

NEGATIVE_EMOTIONS: dict[str, tuple[str, ...]] = {
    "Sadness": ("sad", "unhappy", "down", "blue", "cry", "crying", "tears", "hurt", "heartache", "उदास", "दुखी", "udaas", "dukhi"),
    "Loneliness": ("lonely", "alone", "isolated", "no one around", "nobody talks to me", "disconnected", "अकेला", "अकेली", "akela", "akeli"),
    "Anger": ("angry", "mad", "furious", "rage", "fuming", "pissed", "hate", "गुस्सा", "क्रोध", "gussa"),
    "Frustration": ("frustrated", "frustrating", "fed up", "sick of", "stuck", "annoying", "unfair"),
    "Irritation": ("irritated", "irritating", "annoyed", "aggravated", "on edge", "snappy"),
    "Fear": ("fear", "afraid", "scared", "terrified", "frightened", "dread", "डर", "darr", "dar"),
    "Worry": ("worried", "worry", "worrying", "concerned", "uneasy", "what if", "चिंता", "chinta"),
    "Anxiety": ("anxious", "anxiety", "panic", "heart racing", "nervous", "restless", "घबराहट", "ghabrahat"),
    "Overthinking": ("overthinking", "can't stop thinking", "racing thoughts", "replaying in my head", "spiraling", "can't stop worrying"),
    "Stress": ("stressed", "stress", "pressure", "overwhelmed", "overwhelm", "piling up", "stretched thin", "तनाव", "तनावग्रस्त", "tension"),
    "Guilt": ("guilty", "guilt", "my fault", "feel bad about", "blame myself", "shouldn't have"),
    "Shame": ("ashamed", "shame", "embarrassed", "humiliated", "pathetic", "not enough"),
    "Regret": ("regret", "regretting", "wish i hadn't", "wish i had", "mistake"),
    "Disappointment": ("disappointed", "disappointing", "let down", "fell short", "expected more"),
    "Hopelessness": ("hopeless", "pointless", "nothing will change", "no way out", "giving up", "निराश"),
    "Jealousy": ("jealous", "jealousy", "possessive"),
    "Envy": ("envious", "envy", "wish i had their"),
    "Insecurity": ("insecure", "insecurity", "self-doubt", "not good enough", "inferior", "behind everyone", "imposter"),
    "Rejection": ("rejected", "rejection", "left out", "ignored", "ghosted", "unwanted", "turned down"),
    "Grief": ("grief", "grieving", "mourning", "passed away", "lost my", "heartbroken", "miss them"),
    "Emotional exhaustion": ("exhausted", "burnout", "burnt out", "drained", "empty", "can't keep up", "running on empty", "worn out", "thaka"),
    "Helplessness": ("helpless", "powerless", "can't do anything", "out of my control", "no control"),
}

COMPLEX_NEUTRAL_EMOTIONS: dict[str, tuple[str, ...]] = {
    "Emotional numbness": ("numb", "don't feel anything", "feel nothing", "can't feel", "blank inside", "empty inside"),
    "Confusion": ("confused", "don't know what i feel", "don't know how i feel", "mixed up", "hard to explain"),
    "Disconnection": ("disconnected", "detached", "zoned out", "on autopilot", "distant from everyone"),
    "Uncertainty": ("uncertain", "unsure", "don't know what to do", "lost", "indecisive", "torn between"),
}

_NEGATION_WORDS = {
    "not", "no", "never", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
    "cant", "can't", "wont", "won't", "hardly", "barely", "नहीं", "nahi", "nahin",
}

# ---------------------------------------------------------------------
# 2. Contextual pattern rules (meaning beyond simple emotion keywords)
# ---------------------------------------------------------------------

CONTEXT_PATTERNS: list[dict[str, Any]] = [
    {
        "id": "comparison",
        "patterns": [
            r"everyone\s+(is|seems)\s+(doing\s+)?better\s+than\s+me",
            r"everyone\s+(is|seems)\s+moving\s+forward\s+except\s+me",
            r"falling\s+behind",
            r"behind\s+everyone",
            r"comparing\s+myself",
            r"everyone\s+else\s+(has|is)\s+(it\s+figured|ahead|successful)",
        ],
        "emotions": ["Insecurity", "Frustration", "Worry"],
        "mixed": True,
        "concern": "Self-comparison & fear of falling behind",
        "summary": "It sounds like you may be measuring your path against others and feeling discouraged or behind.",
        "suggestion": "Try noticing one small step you've moved forward on lately—everyone's timeline unfolds differently.",
        "reply_opener": "That can be a really discouraging feeling, especially when it feels like you're constantly comparing your progress with other people. Everyone's path moves at a different pace.",
        "reply_tip": "Comparison tends to show us other people's highlights without showing their private struggles or timing. Stepping back for a moment to focus on one small thing that matters to you can make things feel steadier.",
        "reply_question": "Can I ask what makes you feel like you're falling behind right now?",
    },
    {
        "id": "numbness",
        "patterns": [
            r"(i\s+)?don'?t\s+feel\s+anything",
            r"feel(ing)?\s+(totally\s+|completely\s+|so\s+)?numb",
            r"nothing\s+(really\s+)?feels?\s+(real|anything|good|bad)",
            r"running\s+on\s+autopilot",
        ],
        "emotions": ["Emotional numbness", "Disconnection", "Emotional exhaustion"],
        "mixed": True,
        "concern": "Emotional numbness & disconnection",
        "summary": "It sounds like you may be feeling emotionally numb, distant, or worn down right now.",
        "suggestion": "Sometimes numbness shows up when your mind is tired of carrying a lot. Gentle grounding—like cool water, fresh air, or quiet rest—can help without forcing big feelings.",
        "reply_opener": "Feeling numb or like you can't feel much at all can be unsettling—and often it's your mind's way of protecting itself when you've been emotionally tired for a while.",
        "reply_tip": "You don't need to force strong feelings right away. Even small physical anchors—feeling your feet on the floor, stepping into sunlight, or drinking something warm—can help you feel a bit more present.",
        "reply_question": "When did you first start noticing things feeling flat or distant?",
    },
    {
        "id": "lonely_around_people",
        "patterns": [
            r"lonely\s+(even\s+)?(around|with|surrounded\s+by)\s+(people|friends|everyone|family)",
            r"surrounded\s+by\s+(people|friends|everyone).{0,28}(alone|lonely|empty)",
            r"laughed\s+with\s+.{0,28}(still\s+feel\s+empty|still\s+sad|still\s+lonely)",
        ],
        "emotions": ["Loneliness", "Sadness", "Disconnection"],
        "mixed": True,
        "concern": "Feeling disconnected around others",
        "summary": "It sounds like you had moments around others while still carrying an underlying sense of emptiness or loneliness.",
        "suggestion": "Being around people isn't always the same as feeling understood. Even one honest conversation with someone you trust can feel very different from small talk.",
        "reply_opener": "It can feel especially lonely to be around people—or even share laughs—and still feel empty or disconnected underneath.",
        "reply_tip": "That mixed experience makes a lot of sense; surface moments don't always reach the deeper feeling of wanting to feel genuinely seen and understood.",
        "reply_question": "Do you feel like there's something specific you've been holding back from the people around you?",
    },
    {
        "id": "anger_unclear_cause",
        "patterns": [
            r"angry\s+at\s+everyone.{0,24}(don'?t\s+know\s+why|no\s+reason)",
            r"(mad|irritated|frustrated).{0,24}(don'?t\s+know\s+why|for\s+no\s+reason)",
        ],
        "emotions": ["Anger", "Frustration", "Confusion"],
        "mixed": True,
        "concern": "Anger with an unclear trigger",
        "summary": "It sounds like you're feeling frustrated or on edge without a clear single reason standing out yet.",
        "suggestion": "Give yourself a brief pause before reacting. Sometimes built-up tiredness, stress, or small unexpressed frustrations spill over as sudden anger.",
        "reply_opener": "Feeling angry at everyone without being sure why can be really draining—and often anger is sitting on top of stress, tiredness, or smaller frustrations that piled up quietly.",
        "reply_tip": "Taking a quick breather or jotting down what the last couple of days looked like can sometimes help spot what's actually wearing down your patience.",
        "reply_question": "Aside from the irritation itself, have you felt extra tired, pressured, or stretched thin lately?",
    },
    {
        "id": "happy_but_anxious",
        "patterns": [
            r"(happy|excited|glad|good).{0,24}\b(but|yet|though)\b.{0,24}(anxious|scared|worried|nervous|sad|empty|lonely)",
            r"(relieved).{0,24}\b(but|yet|though)\b.{0,24}(sad|scared|worried|empty|lost)",
            r"(proud).{0,24}\b(but|yet|though)\b.{0,24}(insecure|anxious|scared|not\s+enough|doubt)",
            r"(overwhelmed).{0,24}\b(but|yet|though)\b.{0,24}(motivated|excited|hopeful|grateful)",
        ],
        "emotions": [],  # populated dynamically from lexical scan
        "mixed": True,
        "concern": "Mixed or conflicting emotions",
        "summary": "Your message holds two different feelings at the same time—it's completely normal for emotions to overlap like that.",
        "suggestion": "Try naming both feelings without picking just one. You're allowed to feel grateful or proud while also feeling nervous or tired.",
        "reply_opener": "It sounds like you're holding more than one feeling at once, and honestly, mixed emotions are some of the most human experiences there are.",
        "reply_tip": "You don't have to force yourself into just one mood. Acknowledging both sides gently can take a lot of pressure off trying to 'fix' how you feel.",
        "reply_question": "Which of those feelings feels loudest for you right now?",
    },
    {
        "id": "guilty_no_reason",
        "patterns": [
            r"guilty.{0,28}(nothing\s+wrong|didn'?t\s+do\s+anything|no\s+reason|resting|taking\s+a\s+break)",
        ],
        "emotions": ["Guilt", "Insecurity", "Stress"],
        "mixed": True,
        "concern": "Unnecessary guilt & self-pressure",
        "summary": "It sounds like you may be feeling guilty even when you haven't done anything wrong—often a sign of high pressure on yourself.",
        "suggestion": "Notice whether you'd judge a close friend the same way. Resting or having limits isn't something to apologize for.",
        "reply_opener": "Feeling guilty even when you haven't done anything wrong can feel really heavy—it often happens when you hold yourself to very strict standards or feel responsible for everyone else.",
        "reply_tip": "A gentle check is asking: 'If a friend were in my exact shoes, would I blame them?' Usually the answer shows you deserve more kindness than you're giving yourself.",
        "reply_question": "Where do you think that feeling of guilt is hitting hardest right now?",
    },
    {
        "id": "fear_of_failure",
        "patterns": [
            r"(afraid|scared|terrified|fear)\s+of\s+(failing|failure|messing\s+up|disappointing)",
            r"what\s+if\s+i\s+fail",
            r"don'?t\s+want\s+to\s+let\s+everyone\s+down",
        ],
        "emotions": ["Fear", "Anxiety", "Insecurity"],
        "mixed": True,
        "concern": "Fear of failure & self-expectation",
        "summary": "It sounds like you're carrying real pressure around doing well and worrying about falling short.",
        "suggestion": "Break the next step down into one tiny, doable piece instead of judging the entire outcome right now.",
        "reply_opener": "Worrying about failing usually shows how much you care—and at the same time, it can make even starting feel paralyzing.",
        "reply_tip": "Trying to focus on one small controllable step (like 15 minutes of practice or a rough draft) helps pull the pressure back from the huge 'what if' outcome.",
        "reply_question": "What feels scariest about the possibility of things not going perfectly?",
    },
    {
        "id": "trapped_decisions",
        "patterns": [
            r"trapped\s+between",
            r"torn\s+between",
            r"can'?t\s+decide\s+between",
            r"stuck\s+between\s+.{0,25}\s+and\s+",
        ],
        "emotions": ["Uncertainty", "Stress", "Confusion"],
        "mixed": True,
        "concern": "Decision stress & uncertainty",
        "summary": "It sounds like you're feeling pulled between different choices and unsure which path feels right.",
        "suggestion": "Write down the two options with just one honest pro, one honest concern, and what aligns most with your values.",
        "reply_opener": "Feeling trapped between important choices can be mentally exhausting—especially when every option comes with trade-offs.",
        "reply_tip": "Instead of hunting for the 'perfect' choice, it can help to ask which option feels more aligned with what you want to learn or protect right now.",
        "reply_question": "What are the main two directions pulling at you?",
    },
    {
        "id": "confused_feelings",
        "patterns": [
            r"confused\s+about\s+(my\s+)?(feelings|emotions)",
            r"don'?t\s+know\s+(what|how)\s+i('?m|\s+am)?\s+feel",
            r"hard\s+to\s+explain\s+how\s+i\s+feel",
        ],
        "emotions": ["Confusion", "Uncertainty"],
        "mixed": False,
        "concern": "Sorting through unclear feelings",
        "summary": "It sounds like your feelings feel tangled or hard to put into words right now—and that's okay.",
        "suggestion": "You don't need a neat label. Try finishing the sentence: 'Today, my mind feels mostly ___ and my energy feels ___.'",
        "reply_opener": "Not knowing exactly what you're feeling is completely okay—emotions don't always show up with neat labels.",
        "reply_tip": "Sometimes starting with something simpler—like whether your energy feels heavy, restless, flat, or calm—helps the picture slowly come into focus.",
        "reply_question": "If you had to describe the feeling as a weather pattern or energy level, what would come closest?",
    },
]

# ---------------------------------------------------------------------
# 3. Triggers & broad mental well-being life situations
# ---------------------------------------------------------------------

TRIGGER_RULES: list[tuple[str, str]] = [
    ("exams or studies", r"\b(exam|exams|study|studies|college|school|assignment|grades|university|professor|syllabus)\b"),
    ("work or deadlines", r"\b(work|job|boss|office|coworker|deadline|deadlines|project|career|workload|meeting)\b"),
    ("a breakup or relationship", r"\b(breakup|broke up|ex|boyfriend|girlfriend|partner|relationship|divorce|cheat\w*|heartbroken)\b"),
    ("family dynamics", r"\b(family|parents|mom|mother|dad|father|brother|sister|sibling|home)\b"),
    ("friendship concerns", r"\b(friend|friends|friendship|best friend|left out|ghosted)\b"),
    ("grief or loss", r"\b(grief|grieving|passed away|funeral|death|lost my|miss them)\b"),
    ("body image or self-view", r"\b(body image|my appearance|look ugly|hate my body|weight|fat|skinny|mirror)\b"),
    ("sleep or tiredness", r"\b(sleep|insomnia|sleepless|tired|exhausted|fatigue|up all night|can't sleep)\b"),
    ("comparing with others", r"\b(better than me|falling behind|comparing myself|everyone else)\b"),
    ("uncertainty about the future", r"\b(future|next year|what to do with my life|uncertain|career path|graduation)\b"),
    ("a tough decision", r"\b(trapped between|torn between|can't decide|stuck between|big decision)\b"),
]

LIFE_TOPIC_RESPONSES: list[dict[str, Any]] = [
    {
        "topic": "breakup_relationship",
        "patterns": [r"\b(breakup|broke up|ex-|my ex|relationship|boyfriend|girlfriend|partner|heartbroken|ghosted)\b"],
        "concern": "Relationship difficulties & breakup",
        "opener": "Relationship pain and breakups can ache deeply—even when part of you understands why things happened.",
        "tip": "Be patient with the waves of feeling. Giving yourself space from constant reminders, eating and resting steadily, and leaning on people who care about you can gently soften the sharpest days.",
        "question": "What's been sitting heaviest on your heart about this situation?",
    },
    {
        "topic": "grief",
        "patterns": [r"\b(grief|grieving|mourning|passed away|funeral|died|lost my)\b"],
        "concern": "Grief and loss",
        "opener": "I'm truly sorry for your loss. Grief rarely moves in a straight line, and it makes complete sense for things to feel tender, exhausting, or unreal.",
        "tip": "Let yourself take things one hour at a time. You don't have to 'move on' on anyone else's schedule—talking with someone safe or writing down memories when you feel ready can help carry the weight.",
        "question": "Would you like to share a little about who or what you're missing right now?",
    },
    {
        "topic": "family_conflict",
        "patterns": [r"\b(family|parents|mom|mother|dad|father|sibling|brother|sister)\b.{0,30}\b(fight|arguing|argument|yelling|conflict|pressure|toxic|control|disappointed|understand)\b|\b(fight|arguing|argument|conflict)\b.{0,25}\b(family|parents|mom|dad)\b"],
        "concern": "Family conflict",
        "opener": "Conflict with family can hit extra close to home because those relationships carry so much history and expectation.",
        "tip": "When tensions run high, stepping into another room for a few minutes before replying can protect your peace and give you clarity about what boundary matters most.",
        "question": "What part of the disagreement has left you feeling most drained or unheard?",
    },
    {
        "topic": "friendship",
        "patterns": [r"\b(friend|friends|friendship)\b.{0,30}\b(left out|ignore|fight|argument|drift|distant|fake|hurt|betray)\b"],
        "concern": "Friendship difficulties",
        "opener": "Friendship hurts can quietly sting just as much as any other relationship—especially when you feel left out or drifting apart.",
        "tip": "Before assuming the worst, pausing to notice facts versus fears—or calmly checking in with one friend you trust—can help bring clarity.",
        "question": "Has this shift with your friend(s) happened suddenly, or been building over time?",
    },
    {
        "topic": "body_image",
        "patterns": [r"\b(body image|hate my body|look ugly|ugly|too fat|too skinny|appearance|insecure about how i look)\b"],
        "concern": "Body image & self-compassion",
        "opener": "Carrying harsh thoughts about how you look can be exhausting and quietly affect the rest of your day.",
        "tip": "One gentle shift is focusing on what your body lets you do rather than judging how it looks—and curating feeds or spaces that leave you feeling calmer instead of comparing.",
        "question": "Are there particular moments or triggers where those self-critical thoughts show up loudest?",
    },
    {
        "topic": "procrastination",
        "patterns": [r"\b(procrastinat\w*|no motivation|unmotivated|keep putting off|can'?t start|lazy|stuck doing nothing)\b"],
        "concern": "Procrastination & motivation",
        "opener": "Struggling to start isn't necessarily laziness—very often it's overwhelm, perfectionism, or tiredness disguising itself as avoidance.",
        "tip": "Shrink the first step until it feels almost too easy: open the file, write one messy line, or set a gentle 5-minute timer with permission to stop afterward.",
        "question": "What task have you been avoiding, and what feels hardest about starting it?",
    },
    {
        "topic": "anger_management",
        "patterns": [r"\b(angry|furious|rage|temper|losing my cool|frustrated|irritated|mad at)\b"],
        "concern": "Managing anger & frustration",
        "opener": "It sounds like frustration or anger is running strong right now, and that energy can feel intense in the body.",
        "tip": "Giving yourself a short physical reset—slow exhales, walking away for 2 minutes, or writing the uncensored thought privately before responding—often helps protect what matters to you.",
        "question": "What feels like the core frustration underneath that anger?",
    },
    {
        "topic": "self_esteem",
        "patterns": [r"\b(self[- ]esteem|low confidence|not good enough|hate myself|self[- ]doubt|imposter|feel worthless|insecurity)\b"],
        "concern": "Self-esteem & confidence",
        "opener": "When self-doubt gets loud, it can start sounding like truth even when it's only a harsh habit of thought.",
        "tip": "Notice one small promise you kept to yourself recently, or phrase the thought more fairly—e.g., 'I'm struggling with this part right now' instead of 'I'm not good enough.'",
        "question": "What kind of self-talk has been showing up most for you lately?",
    },
    {
        "topic": "overthinking",
        "patterns": [r"\b(overthinking|can'?t stop thinking|racing thoughts|ruminat\w*|replaying in my head|spiraling)\b"],
        "concern": "Overthinking & racing thoughts",
        "opener": "Overthinking can feel like your mind is running laps without letting you rest.",
        "tip": "Try separating what you can act on today from what's just a 'what if.' Writing the loop down on paper—and asking 'is this a fact or a worry?'—can slow the spiral.",
        "question": "What thought keeps looping back the most right now?",
    },
    {
        "topic": "life_uncertainty",
        "patterns": [r"\b(uncertain about (my |the )?future|don'?t know what to do with my life|who am i|identity|feel lost in life|quarter[- ]life|purpose)\b"],
        "concern": "Life uncertainty & self-understanding",
        "opener": "Feeling uncertain about your direction or who you're becoming can feel unsettling—and it's also a very common part of growing.",
        "tip": "You don't need the whole 5-year map today. Picking one small curiosity or value to explore this week often brings more clarity than trying to solve everything at once.",
        "question": "What area of your life feels most open-ended or uncertain right now?",
    },
    {
        "topic": "sleep",
        "patterns": [r"\b(sleep|insomnia|tired|exhausted|can'?t sleep|fatigue|sleepless)\b"],
        "concern": "Sleep & rest",
        "opener": "It sounds like running low on rest may have been wearing on you, and that can make everything else feel heavier.",
        "tip": "Tonight, you might try stepping away from screens 30 minutes before bed, keeping the room dim, and jotting down tomorrow's worries on paper so your mind gets a break.",
        "question": "What usually keeps you up or drains your energy most at night?",
    },
    {
        "topic": "pressure",
        "patterns": [r"\b(exam|exams|study|studies|work|deadline|college|school|job|pressure|burnout|burnt out|tension|stressed|stress|overwhelmed|overwhelm|तनाव)\b"],
        "concern": "Everyday, academic, or work pressure",
        "opener": "Thank you for sharing that. Feeling stressed and under pressure can be exhausting, especially when a lot is happening at once.",
        "tip": "You don't have to solve everything right now. Sometimes taking a small pause—maybe a short break, a few slow breaths, or focusing on just one small thing at a time—can help.",
        "question": "Is there something in particular that's been making you feel overwhelmed lately?",
    },
    {
        "topic": "anxiety",
        "patterns": [r"\b(anxious|anxiety|panic|worried|worry|heart racing|nervous|darr|घबराहट|चिंता)\b"],
        "concern": "Anxiety & worry",
        "opener": "It sounds like your mind may be working overtime right now, and that can feel exhausting to sit with.",
        "tip": "You could try a **4-4-6 breathing reset** (inhale for 4 seconds, hold for 4, exhale gently for 6, repeated 4 times) or **5-4-3-2-1 grounding** using your surroundings.",
        "question": "Did something specific spark those feelings today, or has the tension been building quietly?",
    },
    {
        "topic": "loneliness",
        "patterns": [r"\b(lonely|alone|nobody|isolated|no friends|disconnected|akela|अकेला)\b"],
        "concern": "Loneliness & connection",
        "opener": "It sounds like things may have felt isolating lately, and feeling disconnected can really hurt.",
        "tip": "Even a tiny step can soften that weight—sending a quick message to someone you trust, spending a little time in a calm shared space, or writing out what you wish someone understood.",
        "question": "Is there one person in your life—even casually—you'd feel okay sending a short hello to?",
    },
    {
        "topic": "sadness",
        "patterns": [r"\b(sad|उदास|दुखी|udaas|dukhi|cry|crying|hurt|disappointed|empty)\b"],
        "concern": "Low mood & sadness",
        "opener": "It sounds like today may be feeling heavy or low, and I'm glad you felt able to share that here.",
        "tip": "You don't need to force cheerfulness—a small anchor like water, stepping near daylight, or jotting down one honest sentence can help give that weight somewhere to sit.",
        "question": "What feels like the hardest part of today right now?",
    },
    {
        "topic": "difficulty_expressing",
        "patterns": [r"\b(hard to talk about|can'?t express|bottl\w* up|keep it inside|don'?t know how to tell)\b"],
        "concern": "Difficulty expressing feelings",
        "opener": "Putting what's inside into words can be genuinely hard—especially if you're used to keeping things quiet.",
        "tip": "Start imperfectly: even a short note, a voice memo just for yourself, or telling someone 'I'm having a rough day and don't need advice yet' can take pressure off.",
        "question": "What usually feels hardest when you try to open up to someone?",
    },
    {
        "topic": "personal_growth",
        "patterns": [r"\b(personal growth|improve myself|healthy habit|self[- ]awareness|boundaries|grow as a person|better version)\b"],
        "concern": "Personal growth & healthy habits",
        "opener": "Taking time to reflect on how you want to grow is a really meaningful step.",
        "tip": "Sustainable growth usually comes from small, repeatable habits—one clear boundary, one honest reflection, or one tiny daily check-in at a time.",
        "question": "What small change would feel most encouraging for you to try this week?",
    },
]

# ---------------------------------------------------------------------
# 4. Plain-language mental well-being education
# ---------------------------------------------------------------------

EDUCATION_TOPICS: list[dict[str, Any]] = [
    {
        "key": "anxiety",
        "patterns": [r"what\s+is\s+(anxiet|panic)", r"explain\s+anxiety", r"how\s+does\s+anxiety\s+work"],
        "title": "Understanding Anxiety",
        "body": (
            "**Anxiety** is your body and mind's natural alarm system reacting to uncertainty or perceived threat. "
            "It can show up as racing thoughts, restlessness, worry, a fast heartbeat, or tense muscles.\n\n"
            "Everyday worry is completely human—it becomes worth extra support when it feels constant, hard to switch off, "
            "or starts getting in the way of sleep, relationships, or daily tasks. Gentle tools like slow breathing, grounding, "
            "and breaking worries into smaller steps can help, and talking with a licensed professional is helpful if it lingers."
        ),
        "follow_up": "Are you asking out of general curiosity, or noticing some of these feelings yourself lately?",
    },
    {
        "key": "burnout",
        "patterns": [r"what\s+is\s+(emotional\s+)?burnout", r"explain\s+burnout"],
        "title": "Understanding Emotional Burnout",
        "body": (
            "**Emotional burnout** happens when ongoing stress lasts longer than your rest and recovery. "
            "Common signs include feeling deeply drained, less motivated, irritable, numb, or detached from things you usually care about.\n\n"
            "It isn't a personal failure—it's usually a signal that you've been carrying too much for too long without enough breathing room. "
            "Rest, setting realistic boundaries, delegating where possible, and sharing the load with supportive people all help."
        ),
        "follow_up": "Have you felt stretched thin for a while, or were you just curious to learn more?",
    },
    {
        "key": "overthinking",
        "patterns": [r"why\s+do\s+(people|i)\s+overthink", r"what\s+is\s+overthinking", r"how\s+to\s+stop\s+overthinking"],
        "title": "Why People Overthink",
        "body": (
            "**Overthinking** is your mind's attempt to prevent mistakes or protect you from uncertainty by replaying "
            "the past or rehearsing 'what ifs.' Unfortunately, spinning on a thought rarely gives certainty—it mostly drains energy.\n\n"
            "Helpful shifts include writing the worry down once, asking *'What is one small step within my control?'*, "
            "or gently redirecting your attention to something physical (like a short walk or breathing exercise)."
        ),
        "follow_up": "Is there a particular thought or decision that's been looping for you lately?",
    },
    {
        "key": "emotional_regulation",
        "patterns": [r"what\s+is\s+emotional\s+regulation", r"how\s+to\s+regulate\s+emotions"],
        "title": "Understanding Emotional Regulation",
        "body": (
            "**Emotional regulation** doesn't mean suppressing or ignoring your feelings. It means noticing what you feel, "
            "understanding what it might be telling you, and choosing a steady, healthy way to respond instead of reacting automatically.\n\n"
            "Simple practices include pausing for a slow breath, naming the feeling ('I feel frustrated right now'), "
            "identifying what triggered it, and giving yourself a short cooling-off moment before acting."
        ),
        "follow_up": "Which emotion feels trickiest to sit with or respond to calmly?",
    },
    {
        "key": "loneliness",
        "patterns": [r"why\s+do\s+i\s+feel\s+lonely", r"what\s+is\s+loneliness"],
        "title": "Why Loneliness Happens",
        "body": (
            "**Loneliness** isn't just about being physically alone—it's the gap between the connection you want and what you currently feel. "
            "That's why someone can feel lonely even in a crowded room or a busy group chat.\n\n"
            "Small, genuine steps—like sharing one honest moment with a trusted person, joining a steady interest group, "
            "or simply being kind to yourself—tend to help more than forcing lots of surface-level socializing."
        ),
        "follow_up": "Does your loneliness feel more about missing company, or missing someone who truly gets you?",
    },
    {
        "key": "self_esteem",
        "patterns": [r"what\s+is\s+self[- ]esteem", r"how\s+to\s+build\s+(self[- ]esteem|confidence)"],
        "title": "Understanding Self-Esteem",
        "body": (
            "**Self-esteem** is the overall way you value and speak to yourself. It naturally shifts with life events, "
            "stress, and the standards you're holding yourself to.\n\n"
            "Healthy self-esteem grows from self-respect and fairness rather than perfection: keeping small promises to yourself, "
            "noticing strengths alongside areas to grow, and speaking to yourself with the patience you'd offer a close friend."
        ),
        "follow_up": "What's one small thing you appreciate about how you've handled things recently?",
    },
    {
        "key": "stress_daily_life",
        "patterns": [r"how\s+does\s+stress\s+affect", r"what\s+is\s+stress"],
        "title": "How Stress Affects Daily Life",
        "body": (
            "**Stress** is the body's response to pressure or demands. In short bursts it can help you focus, "
            "but when it lingers it can affect sleep, energy, patience, concentration, and mood.\n\n"
            "Regular small resets—movement, breaks away from screens, steady sleep, and talking through what's piling up—"
            "give your nervous system room to recover."
        ),
        "follow_up": "Where do you tend to notice stress first—your thoughts, energy, sleep, or mood?",
    },
    {
        "key": "coping",
        "patterns": [r"healthy\s+coping", r"coping\s+(mechanisms|strategies|skills)"],
        "title": "Healthy Coping Strategies",
        "body": (
            "**Healthy coping** gives your feelings a safe outlet without causing harm or burying them forever. Helpful options include:\n"
            "- **Calming your body:** slow exhales (4-4-6), stretching, a short walk, hydration.\n"
            "- **Sorting your mind:** journaling, breaking big tasks into tiny steps, separating facts from worries.\n"
            "- **Connecting:** texting a friend, talking with family, or reaching out to a counselor."
        ),
        "follow_up": "Which of those feels most doable for you on a busy or low-energy day?",
    },
    {
        "key": "academic_pressure",
        "patterns": [r"(manage|handle|deal\s+with)\s+academic\s+pressure", r"(manage|handle)\s+(exam|study)\s+stress"],
        "title": "Managing Academic Pressure",
        "body": (
            "Academic pressure often builds when goals feel huge and time feels tight. Practical ways to ease the load:\n"
            "- Break chapters or assignments into **20–25 minute focused blocks** with real 5-minute breaks.\n"
            "- Focus on progress rather than perfection, and protect sleep so your memory can consolidate.\n"
            "- Talk with a classmate, mentor, or counselor if the workload feels unmanageable."
        ),
        "follow_up": "Which subject or deadline is putting the most pressure on you right now?",
    },
    {
        "key": "seek_support",
        "patterns": [r"when\s+should\s+(someone|i)\s+seek\s+(professional\s+)?(help|support|therapy)", r"do\s+i\s+need\s+therapy"],
        "title": "When to Seek Professional Support",
        "body": (
            "You never have to wait until things reach a crisis to talk to a professional. Reaching out to a licensed counselor, "
            "psychologist, or doctor is especially helpful when:\n"
            "- Heavy stress, sadness, worry, or numbness lasts for more than a couple of weeks.\n"
            "- Feelings start affecting sleep, relationships, studies, or work.\n"
            "- You feel stuck, overwhelmed, or tired of carrying everything alone.\n\n"
            "*(Serene provides educational reflection only—not clinical diagnosis or treatment.)*"
        ),
        "follow_up": "Are you thinking about reaching out for yourself, or for someone you care about?",
    },
]


def _scan_lexicon(low: str, lex: dict[str, tuple[str, ...]]) -> list[str]:
    found: list[str] = []
    for label, phrases in lex.items():
        for phrase in phrases:
            is_ascii = all(c.isascii() for c in phrase)
            pat = re.escape(phrase) if (" " in phrase or not is_ascii) else (r"\b" + re.escape(phrase) + r"\b")
            m = re.search(pat, low)
            if not m:
                continue
            prefix = re.findall(r"[\w'\u0900-\u097F]+", low[: m.start()])[-3:]
            if any(t in _NEGATION_WORDS for t in prefix):
                continue
            if label not in found:
                found.append(label)
            break
    return found


def match_education_topic(text: str) -> dict[str, Any] | None:
    """Return a plain-language educational card if the user asks a wellness question."""
    low = (text or "").lower().strip()
    for item in EDUCATION_TOPICS:
        if any(re.search(pat, low) for pat in item["patterns"]):
            return item
    return None


def match_life_topic(text: str) -> dict[str, Any] | None:
    """Return the closest matching mental well-being life situation for a message."""
    low = (text or "").lower()
    for item in LIFE_TOPIC_RESPONSES:
        if any(re.search(pat, low) for pat in item["patterns"]):
            return item
    return None


def _valence_of(emotions: list[str]) -> str:
    has_pos = any(e in POSITIVE_EMOTIONS for e in emotions)
    has_neg = any(e in NEGATIVE_EMOTIONS for e in emotions)
    if has_pos and has_neg:
        return "mixed"
    if has_pos:
        return "positive"
    if has_neg:
        return "negative"
    if any(e in COMPLEX_NEUTRAL_EMOTIONS for e in emotions):
        return "complex"
    return "neutral"


def _detect_trigger(low: str) -> str | None:
    for label, pat in TRIGGER_RULES:
        if re.search(pat, low):
            return label
    return None


def understand_emotions(
    text: str,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze broad emotions, mixed feelings, context, trigger, uncertainty, and tone shift."""
    clean = (text or "").strip()
    low = clean.lower()
    words = re.findall(r"[\w'\u0900-\u097F]+", low)

    pos_found = _scan_lexicon(low, POSITIVE_EMOTIONS)
    neg_found = _scan_lexicon(low, NEGATIVE_EMOTIONS)
    cmp_found = _scan_lexicon(low, COMPLEX_NEUTRAL_EMOTIONS)

    context_hit = None
    for rule in CONTEXT_PATTERNS:
        if any(re.search(pat, low) for pat in rule["patterns"]):
            context_hit = rule
            break

    all_emotions: list[str] = []
    if context_hit and context_hit["emotions"]:
        for e in context_hit["emotions"]:
            if e not in all_emotions:
                all_emotions.append(e)
    for bucket in (neg_found, cmp_found, pos_found):
        for e in bucket:
            if e not in all_emotions:
                all_emotions.append(e)

    # Mixed feelings if contrasting positive + negative OR explicit context rule
    has_contrast_word = bool(re.search(r"\b(but|yet|though|although|even though|still feel)\b", low))
    is_mixed = bool(
        (pos_found and neg_found)
        or (context_hit and context_hit.get("mixed"))
        or (cmp_found and (pos_found or neg_found))
        or (has_contrast_word and len(all_emotions) >= 2)
    )

    trigger = _detect_trigger(low)
    education = match_education_topic(clean)
    is_personal_education = bool(
        education and re.search(r"\b(i\s+feel|i'?m|i\s+am|my\s+|help\s+me|why\s+do\s+i)\b", low)
    )
    life_topic = match_life_topic(clean)

    # Uncertainty when very short or no clear emotional/contextual signal
    is_uncertain = len(all_emotions) == 0 and context_hit is None and education is None
    if len(words) <= 2 and not all_emotions and not context_hit:
        is_uncertain = True

    valence = "mixed" if is_mixed else _valence_of(all_emotions)

    # Check gentle emotional shift across earlier user turns (only when ≥1 prior user turn exists)
    shift_note = None
    if history:
        prior_users = [str(m.get("content", "")) for m in history if m.get("role") == "user"]
        if prior_users:
            prev_low = prior_users[-1].lower()
            prev_pos = _scan_lexicon(prev_low, POSITIVE_EMOTIONS)
            prev_neg = _scan_lexicon(prev_low, NEGATIVE_EMOTIONS)
            prev_val = _valence_of(prev_pos + prev_neg)
            if prev_val == "negative" and valence == "positive":
                shift_note = "Compared with your earlier message, this one sounds a little lighter or steadier."
            elif prev_val == "positive" and valence == "negative":
                shift_note = "Compared with your earlier message, this one seems to carry a bit more weight or tension."
            elif prev_val == "negative" and valence == "mixed":
                shift_note = "Alongside the heavier feelings mentioned earlier, this message also holds some mixed thoughts."

    return {
        "emotions": all_emotions,
        "positive_emotions": pos_found,
        "negative_emotions": neg_found,
        "complex_emotions": cmp_found,
        "main_emotion": all_emotions[0] if all_emotions else None,
        "secondary_emotions": all_emotions[1:4],
        "is_mixed": is_mixed,
        "is_uncertain": is_uncertain,
        "valence": valence,
        "trigger": trigger,
        "context_hit": context_hit,
        "life_topic": life_topic,
        "education": education,
        "is_personal_education": is_personal_education,
        "shift_note": shift_note,
    }
