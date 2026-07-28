"""
utils/movie_helpers.py
Frontend helper utilities — purely UI/data-access helpers.
NO ML logic. NO backend logic.
Calls read-only data sources only (CSV files, TMDB API).
"""
import json
import streamlit as st
import pandas as pd


# ── CACHED DATA LOADERS ────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def get_movies_df() -> pd.DataFrame:
    """Load and cache the raw TMDB movies CSV for UI lookups (no ML processing)."""
    df = pd.read_csv('tmdb_5000_movies.csv')
    return df


@st.cache_data(show_spinner=False)
def get_all_titles() -> list:
    """Return a sorted list of all movie titles from the CSV for dropdown population."""
    df = get_movies_df()
    return sorted(df['title'].dropna().unique().tolist())


@st.cache_data(show_spinner=False)
def get_genre_list() -> list:
    """Return a sorted list of all unique genres extracted from the TMDB movies CSV."""
    df = get_movies_df()
    genres = set()
    for raw in df['genres'].dropna():
        try:
            parsed = json.loads(raw)
            for g in parsed:
                genres.add(g['name'])
        except Exception:
            pass
    return ['All'] + sorted(genres)


# ── LOOKUP HELPERS ─────────────────────────────────────────────────────────────

def get_tmdb_id_from_title(title: str, movies_df: pd.DataFrame) -> int | None:
    """
    Look up the TMDB numeric ID for a given movie title from the CSV.
    Returns None if title is not found.
    Uses the same duplicate-resolution strategy as the backend:
    most recent release_date first, then lowest id as tiebreaker.
    """
    matches = movies_df[movies_df['title'] == title].copy()
    if matches.empty:
        return None

    # Deterministic duplicate resolution — most recent release date, then lowest id
    matches['_release_dt'] = pd.to_datetime(matches['release_date'], errors='coerce')
    matches = matches.sort_values(
        ['_release_dt', 'id'],
        ascending=[False, True],
        na_position='last'
    )
    return int(matches.iloc[0]['id'])


def get_release_year(details: dict) -> str:
    """Extract 4-digit release year from TMDB details dict."""
    rd = details.get('release_date', '')
    if rd and len(rd) >= 4:
        return rd[:4]
    return '-'


# ── FORMAT HELPERS ─────────────────────────────────────────────────────────────

def format_runtime(minutes: int | float) -> str:
    """Convert raw minutes integer to human-readable '2h 28m' format."""
    try:
        minutes = int(minutes)
        if minutes <= 0:
            return '-'
        h, m = divmod(minutes, 60)
        if h > 0 and m > 0:
            return f"{h}h {m}m"
        elif h > 0:
            return f"{h}h"
        else:
            return f"{m}m"
    except (TypeError, ValueError):
        return '-'


def format_currency(value: int | float) -> str:
    """Format large numbers as $1.2B / $450M / $12K for display."""
    try:
        value = float(value)
        if value <= 0:
            return '-'
        if value >= 1_000_000_000:
            return f"${value/1_000_000_000:.1f}B"
        if value >= 1_000_000:
            return f"${value/1_000_000:.0f}M"
        if value >= 1_000:
            return f"${value/1_000:.0f}K"
        return f"${value:.0f}"
    except (TypeError, ValueError):
        return '-'


def star_rating_html(rating: float, max_rating: float = 10.0) -> str:
    """Generate HTML star rating display (out of 5 stars, scaled from 10)."""
    try:
        stars = round((float(rating) / max_rating) * 5)
        stars = max(0, min(5, stars))
        full = '★' * stars
        empty = '☆' * (5 - stars)
        return f'<span style="color:#f5c518;font-size:1rem">{full}</span><span style="color:#3a3a4a;font-size:1rem">{empty}</span>'
    except Exception:
        return '☆☆☆☆☆'


def truncate(text: str, max_chars: int = 200) -> str:
    """Truncate overview text with ellipsis for card display."""
    if not text:
        return ''
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + '…'
