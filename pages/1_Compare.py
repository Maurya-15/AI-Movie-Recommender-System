"""
pages/1_Compare.py
Side-by-side premium movie comparison with AI Verdict.
Strictly Read-Only access to the backend ML layers.
"""

import streamlit as st
import pandas as pd
import numpy as np

# ── Backend Integration (Read-Only) ────────────────────────────────────────────
from src.similarity_engine import SimilarityEngine, MovieNotFoundError
from src.model_loader import ModelLoader
from src.config import QUALITY_WEIGHT, SIMILARITY_WEIGHT

# ── Frontend Helpers (No ML Logic) ─────────────────────────────────────────────
from tmdb import fetch_movie_details_v3
from utils.ui_components import inject_css, render_sidebar_nav, render_page_header
from utils.movie_helpers import get_all_titles, get_movies_df, get_tmdb_id_from_title
from ai_verdict import generate_ai_verdict

st.set_page_config(page_title="Compare Movies", page_icon="⚖️", layout="wide", initial_sidebar_state="expanded")
inject_css()

# ── SESSION STATE ──────────────────────────────────────────────────────────────
if 'compare_movie_left' not in st.session_state:
    st.session_state.compare_movie_left = st.session_state.get('compare_movie_1')
if 'compare_movie_right' not in st.session_state:
    st.session_state.compare_movie_right = st.session_state.get('compare_movie_2')
if 'favorite_movies' not in st.session_state:
    st.session_state.favorite_movies = []

with st.sidebar:
    render_sidebar_nav()

# ── CACHED BACKEND ACCESS ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_engine():
    e = SimilarityEngine()
    e.load()
    return e

@st.cache_resource(show_spinner=False)
def get_model():
    m = ModelLoader()
    m.load_model()
    return m

engine = get_engine()
model = get_model()
all_titles = get_all_titles()
movies_df = get_movies_df()

# ── PAGE LAYOUT ────────────────────────────────────────────────────────────────
render_page_header("⚖️ Movie Comparison", "Side-by-side analysis, metadata comparison, and AI Verdicts.")

# Movie Selection Row
col_sel1, col_sel2 = st.columns(2)
with col_sel1:
    idx_left = all_titles.index(st.session_state.compare_movie_left) if st.session_state.compare_movie_left in all_titles else 0
    left_title = st.selectbox("Select Movie A", options=all_titles, index=idx_left, key="sel_left")
    st.session_state.compare_movie_left = left_title
    
with col_sel2:
    default_right = "The Dark Knight" if "The Dark Knight" in all_titles else all_titles[1]
    idx_right = all_titles.index(st.session_state.compare_movie_right) if st.session_state.compare_movie_right in all_titles else all_titles.index(default_right)
    right_title = st.selectbox("Select Movie B", options=all_titles, index=idx_right, key="sel_right")
    st.session_state.compare_movie_right = right_title

if left_title == right_title:
    st.warning("⚠️ You have selected the same movie for both sides. Please choose a different movie for comparison.")
    st.stop()

# ── FETCH DATA ─────────────────────────────────────────────────────────────────
with st.spinner("Fetching data and consulting AI..."):
    tid_left = get_tmdb_id_from_title(left_title, movies_df)
    tid_right = get_tmdb_id_from_title(right_title, movies_df)
    
    details_left = fetch_movie_details_v3(tid_left) if tid_left else {}
    details_right = fetch_movie_details_v3(tid_right) if tid_right else {}
    
    # ML Metadata Context
    row_left = None
    row_right = None
    pred_quality_left = 0.0
    pred_quality_right = 0.0
    sim_score = 0.0
    
    try:
        # Get raw data for prediction
        row_left = engine.find_movie(left_title)
        X_left = engine._movie_metadata.loc[[row_left.name]]
        pred_quality_left = float(model.predict(X_left)[0])
        
        row_right = engine.find_movie(right_title)
        X_right = engine._movie_metadata.loc[[row_right.name]]
        pred_quality_right = float(model.predict(X_right)[0])
        
        # Determine similarity directly from the matrix if it exists
        if hasattr(engine, '_similarity_matrix') and engine._similarity_matrix is not None:
            idx1 = row_left.name
            idx2 = row_right.name
            sim_score = engine._similarity_matrix[idx1][idx2]
            
    except Exception as e:
        st.error(f"Backend data retrieval failed: {e}")

# ── RENDER HERO CARDS ──────────────────────────────────────────────────────────
def render_vertical_hero(title, details, pred_quality):
    """Local helper for vertical comparison cards."""
    poster = details.get('poster', 'https://dummyimage.com/300x450/1a1a27/5c677d.jpg&text=No+Poster')
    backdrop = details.get('backdrop_path')
    backdrop_url = f"https://image.tmdb.org/t/p/w1280{backdrop}" if backdrop else ''
    bg_style = f"background: linear-gradient(to bottom, rgba(26,26,39,0.85) 0%, var(--bg-card) 40%), url('{backdrop_url}') center top/cover no-repeat; background-blend-mode: overlay;" if backdrop_url else "background: var(--bg-card);"
    
    tagline = details.get('tagline', '')
    genres = details.get('genres', [])
    trailer_url = details.get('trailer_url')
    homepage_url = details.get('homepage')
    is_fav = title in st.session_state.favorite_movies
    overview = details.get('overview', 'No overview available.')
    runtime = details.get('runtime', 0)
    language = details.get('language', '-')
    director = details.get('director', 'Unknown')
    cast = details.get('cast', [])
    
    genre_str = ''.join(f'<span class="meta-pill genre">{g}</span>' for g in genres[:3])
    
    from utils.movie_helpers import format_runtime
    run_str = format_runtime(runtime)
    
    st.markdown(f"<div style='{bg_style} border:1px solid var(--border); border-radius:var(--radius-lg); padding:1.5rem; text-align:center;'><img src='{poster}' style='width:200px; border-radius:var(--radius-md); box-shadow:var(--shadow-md); margin-bottom:1rem; position:relative; z-index:2;' /><h3 style='font-weight:800; font-size:1.6rem; margin-bottom:0.2rem; position:relative; z-index:2;'>{title}</h3><p style='color:var(--text-muted); font-style:italic; font-size:0.9rem; margin-bottom:0.5rem;'>\"{tagline}\"</p><p style='color:var(--text-secondary); font-size:0.85rem; margin-bottom:1rem;'>📅 {details.get('release_date', 'Unknown')} &nbsp;|&nbsp; ⏱ {run_str} &nbsp;|&nbsp; 🌐 {language}</p><div style='display:flex; justify-content:center; gap:0.4rem; flex-wrap:wrap; margin-bottom:1rem;'>{genre_str}</div><p style='color:var(--text-secondary); font-size:0.85rem; line-height:1.6; display:-webkit-box; -webkit-line-clamp:4; -webkit-box-orient:vertical; overflow:hidden; margin-bottom:1rem;'>{overview}</p><div style='font-size:0.85rem; margin-bottom:0.4rem;'><strong>Director:</strong> {director}</div><div style='font-size:0.85rem; margin-bottom:1.5rem;'><strong>Cast:</strong> {', '.join(cast[:3])}</div></div>", unsafe_allow_html=True)
    
    b1, b2, b3 = st.columns(3)
    with b1:
        if trailer_url:
            st.link_button("▶ Trailer", trailer_url, use_container_width=True)
    with b2:
        if homepage_url:
            st.link_button("🌐 Site", homepage_url, use_container_width=True)
    with b3:
        fav_lbl = "❤️ Unfav" if is_fav else "🤍 Fav"
        if st.button(fav_lbl, key=f"fav_{title}", use_container_width=True):
            if is_fav:
                st.session_state.favorite_movies.remove(title)
            else:
                st.session_state.favorite_movies.append(title)
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    render_vertical_hero(left_title, details_left, pred_quality_left)
with c2:
    render_vertical_hero(right_title, details_right, pred_quality_right)


# ── COMPARISON TABLE ───────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 📊 Metadata Comparison")

def get_comp_val(d, key, default="-"):
    val = d.get(key)
    return str(val) if val else default
    
from utils.movie_helpers import get_release_year, format_runtime, format_currency

def badge(text, color_class="grey"):
    colors = {"green": "#2ed573", "yellow": "#f5c518", "grey": "#9ba4b5"}
    c = colors.get(color_class, colors["grey"])
    return f'<span style="background:rgba({int(c[1:3],16)},{int(c[3:5],16)},{int(c[5:7],16)},0.15); color:{c}; padding:2px 8px; border-radius:12px; font-size:0.8rem; font-weight:600; border:1px solid rgba({int(c[1:3],16)},{int(c[3:5],16)},{int(c[5:7],16)},0.3);">{text}</span>'

# Determine logic for colored badges (green for better, yellow for similar)
r_left = details_left.get('rating', 0)
r_right = details_right.get('rating', 0)
badge_left = "green" if r_left > r_right + 0.2 else ("yellow" if abs(r_left - r_right) <= 0.2 else "grey")
badge_right = "green" if r_right > r_left + 0.2 else ("yellow" if abs(r_left - r_right) <= 0.2 else "grey")

comp_data = [
    ("Release Year", get_release_year(details_left), get_release_year(details_right)),
    ("Runtime", format_runtime(details_left.get('runtime', 0)), format_runtime(details_right.get('runtime', 0))),
    ("Genres", ", ".join(details_left.get('genres', [])), ", ".join(details_right.get('genres', []))),
    ("Language", get_comp_val(details_left, 'language'), get_comp_val(details_right, 'language')),
    ("Vote Average", f"{r_left} {badge('Winner', badge_left) if badge_left == 'green' else (badge('Tie', 'yellow') if badge_left == 'yellow' else '')}", f"{r_right} {badge('Winner', badge_right) if badge_right == 'green' else (badge('Tie', 'yellow') if badge_right == 'yellow' else '')}"),
    ("Vote Count", get_comp_val(details_left, 'vote_count', "0"), get_comp_val(details_right, 'vote_count', "0")),
    ("Production Companies", ", ".join(details_left.get('production_companies', [])[:2]), ", ".join(details_right.get('production_companies', [])[:2])),
    ("Director", get_comp_val(details_left, 'director'), get_comp_val(details_right, 'director')),
    ("Main Cast", ", ".join(details_left.get('cast', [])[:3]), ", ".join(details_right.get('cast', [])[:3])),
    ("Popularity", f"{float(details_left.get('popularity', 0)):.1f}", f"{float(details_right.get('popularity', 0)):.1f}"),
    ("Status", get_comp_val(details_left, 'status'), get_comp_val(details_right, 'status')),
]

html_rows = ""
for label, v1, v2 in comp_data:
    html_rows += f"<tr><td style='padding:12px 16px; border-bottom:1px solid var(--border); font-weight:600; color:var(--text-muted); width:20%;'>{label}</td><td style='padding:12px 16px; border-bottom:1px solid var(--border); width:40%;'>{v1}</td><td style='padding:12px 16px; border-bottom:1px solid var(--border); width:40%;'>{v2}</td></tr>"

st.markdown(f"<table style='width:100%; border-collapse:collapse; background:var(--bg-card); border-radius:var(--radius-lg); overflow:hidden; border:1px solid var(--border);'><thead><tr style='background:var(--bg-surface);'><th style='padding:16px; text-align:left; border-bottom:1px solid var(--border);'>Feature</th><th style='padding:16px; text-align:left; border-bottom:1px solid var(--border); color:var(--accent-red);'>{left_title}</th><th style='padding:16px; text-align:left; border-bottom:1px solid var(--border); color:var(--accent-blue);'>{right_title}</th></tr></thead><tbody>{html_rows}</tbody></table>", unsafe_allow_html=True)


# ── AI VERDICT ─────────────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 🤖 AI Verdict")

try:
    with st.spinner("Generating deep AI comparative analysis..."):
        # Safely fall back if TMDB data was missing for some reason
        ai_response = generate_ai_verdict(details_left or {}, details_right or {})
        
    st.markdown(f"""
    <div class="verdict-card">
        <div class="verdict-title">✨AIPredicted Quality Analysis</div>
        {ai_response}
    </div>
    """, unsafe_allow_html=True)
    
except Exception as e:
    st.warning("⚠️ **AI Verdict Unavailable:** The generative analysis failed. This could be due to a missing/invalid `GOOGLE_API_KEY`, API rate limits, or a network timeout.")
    st.error(f"Details: {e}")
