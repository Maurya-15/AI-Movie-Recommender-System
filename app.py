"""
app.py — Cinematcher: Discover Page
The main entry point and primary Discover experience.
Integrates movie search, hero display, Movie Vibes, and Hybrid AI Recommendations.

BACKEND INTEGRATION:
  - Recommender.recommend() via src/recommender.py   [READ-ONLY]
  - tmdb.fetch_movie_details_v3()                    [frontend helper]
  - tmdb.fetch_multiple_details_parallel()            [frontend helper]
  - personality.analyze_personality()                 [frontend helper]
  - utils/ui_components.py                            [UI layer only]
  - utils/movie_helpers.py                            [UI layer only]
"""

import streamlit as st
import pandas as pd

# ── Backend (read-only) ────────────────────────────────────────────────────────
import src.config as config
from src.recommender import Recommender
from src.similarity_engine import MovieNotFoundError

# ── Frontend helpers (not ML) ──────────────────────────────────────────────────
from tmdb import fetch_movie_details_v3, fetch_multiple_details_parallel
from utils.ui_components import (
    inject_css, render_page_header, render_hero_card,
    render_personality_section, render_rec_card, render_sidebar_nav
)
from utils.movie_helpers import get_all_titles, get_movies_df, get_tmdb_id_from_title

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cinematcher — Discover",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

inject_css()

# ── SESSION STATE INIT ─────────────────────────────────────────────────────────
if 'favorite_movies' not in st.session_state:
    st.session_state.favorite_movies = []
if 'recent_searches' not in st.session_state:
    st.session_state.recent_searches = []
if 'recommendation_results' not in st.session_state:
    st.session_state.recommendation_results = None
if 'selected_movie' not in st.session_state:
    st.session_state.selected_movie = None
if 'explain_movie' not in st.session_state:
    st.session_state.explain_movie = None
if 'compare_movie_1' not in st.session_state:
    st.session_state.compare_movie_1 = None
if 'compare_movie_2' not in st.session_state:
    st.session_state.compare_movie_2 = None



# ── CACHED RESOURCES ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_recommender() -> Recommender:
    return Recommender()


# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    render_sidebar_nav()

# ── MAIN CONTENT ───────────────────────────────────────────────────────────────
render_page_header(
    "🎬 Discover",
    "Find your next favourite film powered by Hybrid AI Recommendations"
)

all_titles = get_all_titles()
movies_df = get_movies_df()

# ── SEARCH BAR ─────────────────────────────────────────────────────────────────
col_search, col_rec_btn = st.columns([5, 1])
with col_search:
    default_idx = all_titles.index("Inception") if "Inception" in all_titles else 0
    movie_title = st.selectbox(
        "🔍 Search for a Movie",
        options=all_titles,
        index=default_idx,
        key="discover_select",
        label_visibility="collapsed"
    )
with col_rec_btn:
    recommend_clicked = st.button(
        "✨ Recommend",
        type="primary",
        use_container_width=True,
        key="discover_recommend_btn"
    )

# ── HERO CARD — auto-loads on movie selection ──────────────────────────────────
if movie_title:
    tmdb_id = get_tmdb_id_from_title(movie_title, movies_df)

    if tmdb_id:
        with st.spinner(f"Loading {movie_title}..."):
            details = fetch_movie_details_v3(tmdb_id)

        # Track search history (most recent first, capped at 20)
        if movie_title not in st.session_state.recent_searches:
            st.session_state.recent_searches.insert(0, movie_title)
            st.session_state.recent_searches = st.session_state.recent_searches[:20]

        if not details or details.get('title') == 'Unknown':
            st.info(f"No info in dataset for **{movie_title}**.")
        else:
            # Render hero
            render_hero_card(details, movie_title, st.session_state.favorite_movies)

            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

            # Movie Vibes (rule-based, no ML)
            render_personality_section(details)

    else:
        st.warning(f"Could not find TMDB data for **{movie_title}**.")

# ── TRIGGER RECOMMENDATIONS ────────────────────────────────────────────────────
if recommend_clicked and movie_title:
    recommender = get_recommender()
    with st.spinner("🧠 Running Hybrid Ranking Pipeline…"):
        try:
            # Note: We pull a larger candidate pool from the backend to ensure we have enough
            # results to fill the UI.
            # We never duplicate or modify the backend ranking logic here.
            results_df = recommender.recommend(movie_title, top_n=5)
            st.session_state.recommendation_results = results_df
            st.session_state.selected_movie = movie_title
        except MovieNotFoundError as e:
            st.error(f"🔍 Movie not found in similarity index: {e}")
            st.session_state.recommendation_results = None
        except Exception as e:
            st.error(f"Recommendation error: {e}")
            st.session_state.recommendation_results = None

# ── RENDER RECOMMENDATION CARDS ────────────────────────────────────────────────
if (
    st.session_state.recommendation_results is not None
    and st.session_state.selected_movie == movie_title
):
    results_df = st.session_state.recommendation_results

    # Apply client-side rating filter
    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="section-header">
        <h2 class="section-title">✨ Top {len(results_df)} Recommendations</h2>
        <p class="section-sub">Because you selected <strong>{movie_title}</strong></p>
    </div>
    """, unsafe_allow_html=True)

    # Resolve TMDB IDs for all recommended titles
    rec_ids = []
    for _, row in results_df.iterrows():
        tid = get_tmdb_id_from_title(row['Movie Title'], movies_df)
        rec_ids.append(tid)

    # Fetch TMDB metadata for all recommendations (cached, sequential with retry)
    valid_ids = [i for i in rec_ids if i is not None]
    with st.spinner("Loading posters…"):
        fetched = fetch_multiple_details_parallel(valid_ids) if valid_ids else []

    # Build title → details mapping
    details_map = {}
    valid_idx = 0
    for i, (_, row) in enumerate(results_df.iterrows()):
        t = row['Movie Title']
        if rec_ids[i] is not None:
            details_map[t] = fetched[valid_idx]
            valid_idx += 1
        else:
            details_map[t] = None

    filtered_rows = []
    for _, row in results_df.iterrows():
        t = row['Movie Title']
        d = details_map.get(t) or {}
        filtered_rows.append((row, d))

    if not filtered_rows:
        st.info("No recommendations found.")
    else:
        # Render cards in a 5-column grid
        for i in range(0, len(filtered_rows), 5):
            group = filtered_rows[i:i + 5]
            cols = st.columns(len(group))
            for col, (rec_row, rec_details) in zip(cols, group):
                with col:
                    render_rec_card(
                        rec_row,
                        rec_details,
                        st.session_state.favorite_movies,
                        key_suffix=str(i)
                    )
