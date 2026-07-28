"""
personality.py — Rule-Based Expert System for Movie Personality Analysis

Deterministic, reproducible scoring based on movie metadata.
No ML. No randomness. Pure rule-based logic.
"""

from typing import Dict, List


# ── RULE TABLES ──────────────────────────────────────────────────────────────

# Genre → (dimension, points)
GENRE_RULES: List[tuple] = [
    ("Action",        "action",        30),
    ("Adventure",     "adventure",     30),
    ("Comedy",        "humor",         35),
    ("Drama",         "emotion",       30),
    ("Romance",       "romance",       35),
    ("Fantasy",       "fantasy",       35),
    ("Science Fiction","fantasy",      20),
    ("Animation",     "fantasy",       15),
    ("Animation",     "family",        25),
    ("Family",        "family",        40),
    ("Mystery",       "mystery",       35),
    ("Thriller",      "mystery",       20),
    ("Crime",         "mystery",       20),
    ("Crime",         "darkness",      20),
    ("Horror",        "darkness",      40),
    ("Horror",        "violence",      20),
    ("War",           "violence",      30),
    ("War",           "darkness",      20),
    ("History",       "emotion",       15),
    ("Music",         "emotion",       15),
    ("Western",       "adventure",     15),
    ("Documentary",   "family",        10),
]

# Keywords → (dimension, points)
KEYWORD_RULES: List[tuple] = [
    # Action
    ("fight",           "action",    20),
    ("battle",          "action",    20),
    ("combat",          "action",    20),
    ("explosion",       "action",    15),
    ("chase",           "action",    15),
    ("martial arts",    "action",    20),
    ("gun",             "action",    10),
    ("soldier",         "action",    10),
    ("superhero",       "action",    15),
    # Adventure
    ("quest",           "adventure", 20),
    ("journey",         "adventure", 20),
    ("expedition",      "adventure", 20),
    ("survival",        "adventure", 15),
    ("treasure",        "adventure", 15),
    ("escape",          "adventure", 10),
    ("space",           "adventure", 10),
    # Humor
    ("comedy",          "humor",     20),
    ("parody",          "humor",     20),
    ("satire",          "humor",     20),
    ("slapstick",       "humor",     20),
    ("stand-up",        "humor",     15),
    ("funny",           "humor",     15),
    # Emotion
    ("grief",           "emotion",   20),
    ("loss",            "emotion",   15),
    ("redemption",      "emotion",   20),
    ("friendship",      "emotion",   15),
    ("sacrifice",       "emotion",   20),
    ("hope",            "emotion",   15),
    ("betrayal",        "emotion",   15),
    # Fantasy
    ("magic",           "fantasy",   25),
    ("dragon",          "fantasy",   25),
    ("wizard",          "fantasy",   25),
    ("supernatural",    "fantasy",   20),
    ("mythical",        "fantasy",   20),
    ("alien",           "fantasy",   15),
    ("time travel",     "fantasy",   20),
    ("dystopia",        "fantasy",   15),
    # Mystery
    ("detective",       "mystery",   25),
    ("investigation",   "mystery",   20),
    ("conspiracy",      "mystery",   20),
    ("secret",          "mystery",   15),
    ("murder",          "mystery",   15),
    ("spy",             "mystery",   15),
    ("heist",           "mystery",   15),
    # Romance
    ("love",            "romance",   20),
    ("romance",         "romance",   25),
    ("wedding",         "romance",   20),
    ("relationship",    "romance",   15),
    ("couple",          "romance",   15),
    ("heartbreak",      "romance",   15),
    # Violence
    ("war",             "violence",  20),
    ("weapon",          "violence",  15),
    ("assassination",   "violence",  20),
    ("revenge",         "violence",  15),
    ("blood",           "violence",  15),
    ("genocide",        "violence",  25),
    ("torture",         "violence",  25),
    # Darkness
    ("evil",            "darkness",  20),
    ("demon",           "darkness",  25),
    ("monster",         "darkness",  20),
    ("death",           "darkness",  15),
    ("corruption",      "darkness",  15),
    ("psychological",   "darkness",  15),
    ("serial killer",   "darkness",  25),
    # Family Friendly
    ("kids",            "family",    25),
    ("children",        "family",    20),
    ("fairy tale",      "family",    20),
    ("school",          "family",    10),
    ("coming of age",   "family",    15),
]

# Overview emotional keyword scan
OVERVIEW_RULES: List[tuple] = [
    # words → (dimension, points)
    ("love",        "romance",   10),
    ("heart",       "emotion",   8),
    ("soul",        "emotion",   8),
    ("family",      "family",    10),
    ("children",    "family",    8),
    ("fear",        "darkness",  8),
    ("dark",        "darkness",  8),
    ("struggle",    "emotion",   8),
    ("hope",        "emotion",   8),
    ("fight",       "action",    8),
    ("battle",      "action",    8),
    ("laugh",       "humor",     8),
    ("funny",       "humor",     8),
    ("magic",       "fantasy",   8),
    ("mystery",     "mystery",   8),
    ("secret",      "mystery",   8),
    ("adventure",   "adventure", 8),
    ("danger",      "action",    6),
    ("journey",     "adventure", 6),
    ("death",       "darkness",  8),
    ("war",         "violence",  8),
    ("romance",     "romance",   10),
    ("comedy",      "humor",     10),
]

# Runtime boosts
RUNTIME_RULES = [
    (90, "family",  10),   # Short movies tend to be family-friendly
    (150, "emotion", 10),  # Long movies tend to be more dramatic
]


# ── SCORING ENGINE ────────────────────────────────────────────────────────────

DIMENSIONS = ["action", "adventure", "humor", "emotion",
              "fantasy", "mystery", "romance", "violence", "darkness", "family"]

DIMENSION_LABELS = {
    "action":    "⚡ Action",
    "adventure": "🧭 Adventure",
    "humor":     "😄 Humor",
    "emotion":   "💙 Emotion",
    "fantasy":   "✨ Fantasy",
    "mystery":   "🔍 Mystery",
    "romance":   "❤️ Romance",
    "violence":  "💥 Violence",
    "darkness":  "🌑 Darkness",
    "family":    "👨‍👩‍👧 Family Friendly",
}


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def analyze_personality(details: dict) -> Dict[str, float]:
    """
    Rule-Based Expert System: derive personality scores purely from metadata.
    Returns a dict mapping dimension → score (0–100).
    """
    scores: Dict[str, float] = {d: 0.0 for d in DIMENSIONS}

    genres   = [g.lower() for g in details.get("genres", [])]
    keywords = [k.lower() for k in details.get("keywords", [])]
    overview = (details.get("overview") or "").lower()
    runtime  = details.get("runtime", 0) or 0

    # 1. Genre rules
    for genre, dimension, points in GENRE_RULES:
        if genre.lower() in genres:
            scores[dimension] = _clamp(scores[dimension] + points)

    # 2. Keyword rules
    for keyword, dimension, points in KEYWORD_RULES:
        if keyword in keywords:
            scores[dimension] = _clamp(scores[dimension] + points)

    # 3. Overview scan
    for word, dimension, points in OVERVIEW_RULES:
        if word in overview:
            scores[dimension] = _clamp(scores[dimension] + points)

    # 4. Runtime heuristics
    if runtime > 0:
        if runtime < RUNTIME_RULES[0][0]:
            scores[RUNTIME_RULES[0][1]] = _clamp(
                scores[RUNTIME_RULES[0][1]] + RUNTIME_RULES[0][2]
            )
        if runtime > RUNTIME_RULES[1][0]:
            scores[RUNTIME_RULES[1][1]] = _clamp(
                scores[RUNTIME_RULES[1][1]] + RUNTIME_RULES[1][2]
            )

    # 5. Inverse family boost: high violence/darkness → reduce family score
    penalty = (scores["violence"] + scores["darkness"]) * 0.3
    scores["family"] = _clamp(scores["family"] - penalty)

    # 6. Rating boost: highly-rated movies get a small emotion boost
    rating = details.get("rating", 0) or 0
    if rating >= 8.0:
        scores["emotion"] = _clamp(scores["emotion"] + 10)

    # Filter out empty scores and normalize the rest to form a cohesive 100% profile
    filtered_scores = {k: v for k, v in scores.items() if v > 0}
    total = sum(filtered_scores.values())
    
    if total > 0:
        for k in filtered_scores:
            filtered_scores[k] = round((filtered_scores[k] / total) * 100.0)
    else:
        # Fallback if literally zero rules matched
        filtered_scores = {"mystery": 50.0, "emotion": 50.0}

    return filtered_scores


# ── SUMMARY GENERATOR ────────────────────────────────────────────────────────

def generate_personality_summary(scores: Dict[str, float]) -> str:
    """
    Generate a natural-language AI Personality Summary from scores.
    Deterministic — same scores produce the same sentence.
    """
    sorted_dims = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top = sorted_dims[:3]

    label_map = {
        "action":    "Action-driven",
        "adventure": "Adventure-filled",
        "humor":     "Comedic",
        "emotion":   "emotionally rich",
        "fantasy":   "Fantasy and Sci-Fi",
        "mystery":   "Mystery and Thriller",
        "romance":   "Romantic",
        "violence":  "intense and violent",
        "darkness":  "dark and psychological",
        "family":    "Family Friendly",
    }

    if not top:
        return "This movie has an undefined personality based on metadata."

    dominant = label_map.get(top[0][0], top[0][0])
    secondary = label_map.get(top[1][0], top[1][0]) if len(top) > 1 else None
    tertiary = label_map.get(top[2][0], top[2][0]) if len(top) > 2 else None

    dom_score = top[0][1]

    if dom_score >= 80:
        strength = "overwhelmingly"
    elif dom_score >= 60:
        strength = "strongly"
    elif dom_score >= 40:
        strength = "moderately"
    else:
        strength = "gently"

    if secondary and tertiary:
        summary = f"This movie is {strength} {dominant} with a {secondary} undertone and {tertiary} characteristics. "
    elif secondary:
        summary = f"This movie is {strength} {dominant} with a {secondary} undertone. "
    else:
        summary = f"This movie is {strength} {dominant}. "

    # Append notable characteristics
    notes = []
    if scores.get("family", 0) >= 40:
        notes.append("suitable for all ages")
    if scores.get("violence", 0) >= 30:
        notes.append("contains intense or graphic content")
    if scores.get("romance", 0) >= 30:
        notes.append("features a significant romantic storyline")
    if scores.get("humor", 0) >= 30:
        notes.append("delivers strong comedic moments")
    if scores.get("darkness", 0) >= 40:
        notes.append("has a distinctly dark or disturbing tone")

    if notes:
        summary += "It " + ", and ".join(notes) + "."

    return summary
