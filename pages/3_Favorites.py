"""
pages/3_Favorites.py
Premium Movie Library and Watchlist.
Operates entirely on session_state and metadata.
"""

import streamlit as st
import pandas as pd
import random
import io

from utils.ui_components import inject_css, render_sidebar_nav, render_page_header, render_favorite_card
from utils.movie_helpers import get_movies_df, get_tmdb_id_from_title
from tmdb import fetch_movie_details_v3

st.set_page_config(page_title="Favorites", page_icon="❤️", layout="wide", initial_sidebar_state="expanded")
inject_css()

# ── SESSION STATE INITIALIZATION ──────────────────────────────────────────────
session_keys = [
    ('favorite_movies', []),
    ('recent_searches', []),
    ('recommendation_results', []),
    ('selected_movie', "The Matrix"),
    ('compare_movie_left', "The Matrix"),
    ('compare_movie_right', "The Dark Knight"),
    ('explain_movie', "The Matrix")
]
for key, default in session_keys:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    render_sidebar_nav()

render_page_header("❤️ My Library", "Your curated list of favourite movies and recent searches.")
df_raw = get_movies_df()

# ── EMPTY STATE ────────────────────────────────────────────────────────────────
if not st.session_state.favorite_movies:
    st.markdown("<br><br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown(f"""
        <div style="text-align:center; padding:3rem; background:var(--bg-card); border-radius:var(--radius-lg); border:1px dashed var(--border);">
            <div style="font-size:5rem; margin-bottom:1rem;">🍿</div>
            <h2 style="font-weight:800; margin-bottom:1rem;">Your Library is Empty</h2>
            <p style="color:var(--text-muted); margin-bottom:2rem;">You haven't added any movies to your favorites yet. Head over to the Discover page to find your next cinematic masterpiece!</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🚀 Go Discover Movies", use_container_width=True):
            st.toast("Navigate to the Discover page via the sidebar!")
    st.stop()

# ── FETCH DATA ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def fetch_all_favorites(fav_list):
    """Fetch details in bulk efficiently for all favorites."""
    results = []
    for title in fav_list:
        tid = get_tmdb_id_from_title(title, df_raw)
        if tid:
            details = fetch_movie_details_v3(tid)
            if details:
                details['_title'] = title # ensure title is tracked
                results.append(details)
    return results

with st.spinner("Loading library..."):
    fav_details = fetch_all_favorites(st.session_state.favorite_movies)

# ── STATISTICS ─────────────────────────────────────────────────────────────────
st.markdown("### 📊 Library Statistics")

if fav_details:
    total_favs = len(fav_details)
    avg_rating = sum(d.get('rating', 0) for d in fav_details) / total_favs
    avg_runtime = sum(d.get('runtime', 0) for d in fav_details) / total_favs
    
    all_genres = [g for d in fav_details for g in d.get('genres', [])]
    top_genre = max(set(all_genres), key=all_genres.count) if all_genres else "N/A"
    
    all_langs = [d.get('language', '') for d in fav_details if d.get('language')]
    top_lang = max(set(all_langs), key=all_langs.count) if all_langs else "N/A"
    
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(f'<div class="metric-card"><div class="metric-value">{total_favs}</div><div class="metric-label">Total Favorites</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-value">⭐ {avg_rating:.1f}</div><div class="metric-label">Avg Rating</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-value">⏱ {avg_runtime:.0f}m</div><div class="metric-label">Avg Runtime</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-card"><div class="metric-value">{top_genre}</div><div class="metric-label">Top Genre</div></div>', unsafe_allow_html=True)
    c5.markdown(f'<div class="metric-card"><div class="metric-value">{str(top_lang).upper()}</div><div class="metric-label">Top Language</div></div>', unsafe_allow_html=True)

# ── QUICK ACTIONS ──────────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### ⚡ Quick Actions")
qa1, qa2, qa3, qa4, qa5 = st.columns(5)

with qa1:
    if st.button("🗑️ Clear Favorites", use_container_width=True):
        st.session_state.favorite_movies = []
        st.rerun()
with qa2:
    if st.button("🧹 Clear History", use_container_width=True):
        st.session_state.recent_searches = []
        st.rerun()
with qa3:
    if st.button("🔀 Shuffle List", use_container_width=True):
        random.shuffle(st.session_state.favorite_movies)
        st.rerun()
with qa4:
    if st.button("🎲 Random Pick", use_container_width=True):
        if st.session_state.favorite_movies:
            pick = random.choice(st.session_state.favorite_movies)
            st.session_state.selected_movie = pick
            st.toast(f"Random Pick! Navigating to Discover: {pick}")
with qa5:
    # CSV Export
    if fav_details:
        csv_df = pd.DataFrame([{
            'Title': d.get('_title'),
            'Release_Date': d.get('release_date'),
            'Rating': d.get('rating'),
            'Runtime': d.get('runtime'),
            'Genres': ", ".join(d.get('genres', []))
        } for d in fav_details])
        csv_buffer = io.StringIO()
        csv_df.to_csv(csv_buffer, index=False)
        st.download_button("📥 Export CSV", data=csv_buffer.getvalue(), file_name="my_movie_library.csv", mime="text/csv", use_container_width=True)

# ── FAVORITES GRID ─────────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 🎬 My Movie Cards")

# Render in rows of 3 for nice wide cards
for i in range(0, len(fav_details), 3):
    cols = st.columns(3)
    for col, details in zip(cols, fav_details[i:i+3]):
        with col:
            title = details.get('_title')
            render_favorite_card(title, details, key_suffix=str(i))

# ── RECENT SEARCHES ────────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 🕰️ Recent Searches")

recent = st.session_state.recent_searches
if not recent:
    st.info("No recent searches yet. Search for movies in the Discover page!")
else:
    # Show newest first, max 15
    display_recent = list(reversed(recent))[:15]
    
    # Render them as clickable pills using columns
    # We can fit about 5 per row safely
    for i in range(0, len(display_recent), 5):
        r_cols = st.columns(5)
        for col, search_title in zip(r_cols, display_recent[i:i+5]):
            with col:
                if st.button(f"🔍 {search_title}", key=f"hist_{search_title}_{i}", use_container_width=True):
                    st.session_state.selected_movie = search_title
                    st.toast(f"Navigating to Discover: {search_title}")
