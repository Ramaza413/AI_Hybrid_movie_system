"""
Explainer Module – Generates human-readable explanations for each recommendation.
Addresses the "explainable AI" requirement from the project spec.
"""
import pandas as pd
from typing import Dict, Any


def generate_explanation(movie: pd.Series, constraints: Dict[str, Any],
                          ann_score: float, rank: int) -> str:
    """
    Generate a clear, reasoning-based explanation for why a movie was recommended.
    """
    reasons = []

    # Genre match reasoning
    selected = set(constraints.get('genres', []))
    movie_genres = set(movie['genres'].split('|'))
    matched = selected & movie_genres
    if matched:
        reasons.append(f"matches your preferred genre(s): {', '.join(sorted(matched))}")

    # Rating reasoning
    if movie['rating'] >= 8.5:
        reasons.append(f"is critically acclaimed with an IMDb rating of {movie['rating']}")
    elif movie['rating'] >= 7.5:
        reasons.append(f"has a strong IMDb rating of {movie['rating']}")
    else:
        reasons.append(f"meets your minimum rating threshold ({movie['rating']} IMDb)")

    # ANN reasoning
    if ann_score >= 8.0:
        reasons.append(f"the ANN model predicts you'll rate it {ann_score:.1f}/10")
    elif ann_score >= 7.0:
        reasons.append(f"ANN predicts a solid {ann_score:.1f}/10 match for your taste")

    # Year reasoning
    yr_lo, yr_hi = constraints.get('year_range', (1900, 2024))
    if movie['year'] >= 2020:
        reasons.append("it's a recent release within your year preference")
    elif movie['year'] <= 1970:
        reasons.append("it's a timeless classic within your selected time range")

    # Duration reasoning
    d_lo, d_hi = constraints.get('duration_range', (60, 240))
    d_mid = (d_lo + d_hi) / 2
    if abs(movie['duration'] - d_mid) <= 15:
        reasons.append(f"runtime of {int(movie['duration'])} min fits your preferred length perfectly")

    # Language
    lang = constraints.get('language', 'Any')
    if lang != 'Any' and movie['language'] == lang:
        reasons.append(f"is in your preferred language ({lang})")

    if not reasons:
        reasons.append("it satisfies all your constraint criteria")

    explanation = f"Recommended because it {'; '.join(reasons)}."
    return explanation
