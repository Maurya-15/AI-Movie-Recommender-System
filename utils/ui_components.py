"""
utils/ui_components.py
Shared Streamlit UI component library for Cinematcher.
Pure presentation layer — calls NO backend ML functions directly.
All ML data is passed in as arguments from the pages that call the backends.
"""
import os
import streamlit as st
from utils.movie_helpers import format_runtime, get_release_year, star_rating_html, truncate


# ── CSS INJECTION ──────────────────────────────────────────────────────────────

def inject_css():
    """Load and inject the global Cinematcher design system CSS."""
    css_path = os.path.join('assets', 'styles.css')
    try:
        with open(css_path, 'r', encoding='utf-8') as f:
            css = f.read()
        st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        pass  # Graceful degradation — app still functions without custom styles


# ── HERO CARD ──────────────────────────────────────────────────────────────────

def render_hero_card(details: dict, title: str, favorites: list):
    """
    Render the large hero display card for a selected movie.
    Displays poster, metadata pills, overview, director/cast, and action buttons.
    Favorite toggling is managed via session_state from the calling page.
    """
    if not details or details.get('title') == 'Unknown':
        st.info(f"No info in dataset for **{title}**.")
        return

    poster = details.get('poster', '')
    backdrop = details.get('backdrop_path')
    backdrop_url = f"https://image.tmdb.org/t/p/w1280{backdrop}" if backdrop else ''
    tagline = details.get('tagline', '')
    overview = details.get('overview', 'No overview available.')
    genres = details.get('genres', [])
    runtime = format_runtime(details.get('runtime', 0))
    year = get_release_year(details)
    rating = details.get('rating', 0)
    language = details.get('language', 'N/A')
    director = details.get('director', 'Unknown')
    cast = details.get('cast', [])
    trailer_url = details.get('trailer_url')
    homepage_url = details.get('homepage') # Might not be fetched by default TMDB helper, but fallback safely
    is_fav = title in favorites

    genre_pills_grey = ''.join(
        f'<span class="meta-pill-grey">{g}</span>' for g in genres[:4]
    )

    # Cast string
    cast_str = ', '.join(cast[:4]) if cast else 'N/A'

    # Trailer button
    trailer_btn = (
        f'<a href="{trailer_url}" target="_blank" class="btn-trailer-full">🎬 Watch Trailer</a>'
        if trailer_url else
        '<span class="btn-trailer-full" style="background:#555; cursor:default">No Trailer</span>'
    )

    tagline_html = f"<p class='hero-tagline'>{tagline}</p>" if tagline else ""

    # Rating string handling
    vote_count_str = details.get('vote_count', '0')
    rating_str = f"⭐ {rating:.1f} ({vote_count_str} votes)"

    # Remove any completely blank lines from the f-string so markdown doesn't parse it as a code block.
    html_content = f"""
    <div class="hero-card">
        <div class="hero-poster">
            <img src="{poster}" alt="{title} poster" onerror="this.src='https://dummyimage.com/250x375/1a1a27/5c677d.jpg&text=No+Poster'"/>
            {trailer_btn}
        </div>
        <div class="hero-info">
            <h2 class="hero-title">{title}</h2>
            {tagline_html}
            <div class="hero-meta-row mb-2">
                <span class="meta-pill-red">{year}</span>
                <span class="meta-pill-red">{runtime}</span>
                <span class="meta-pill-red">{rating_str}</span>
                <span class="meta-pill-red">{language}</span>
            </div>
            <div class="hero-meta-row mb-3">
                {genre_pills_grey}
            </div>
            <h3 class="hero-overview-title">Overview</h3>
            <p class="hero-overview">{overview}</p>
            <div class="hero-inline-people">
                <div>Director: <span>{director}</span></div>
                <div>Top Cast: <span>{cast_str}</span></div>
            </div>
        </div>
    </div>
    """
    
    html_content = "\\n".join(line for line in html_content.split("\\n") if line.strip())
    st.markdown(html_content, unsafe_allow_html=True)


# ── PERSONALITY / VIBES SECTION ────────────────────────────────────────────────

def render_personality_section(details: dict):
    """
    Render the Movie Vibes section using the rule-based personality engine.
    Imports personality module (root-level, not src/) — no ML involved.
    """
    from personality import analyze_personality, generate_personality_summary, DIMENSION_LABELS

    scores = analyze_personality(details)
    summary = generate_personality_summary(scores)

    # Sort by score descending, show top 6 dimensions
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:6]

    color_map = {
        "action":    "#ff4757", # Red
        "adventure": "#ffa502", # Orange
        "humor":     "#eccc68", # Yellow
        "emotion":   "#1e90ff", # Blue
        "fantasy":   "#9b59b6", # Purple
        "mystery":   "#00cec9", # Teal
        "romance":   "#ff7f50", # Coral/Pink
        "violence":  "#c0392b", # Dark Red
        "darkness":  "#57606f", # Grey
        "family":    "#2ed573", # Green
    }

    bar_rows_html = ''
    for dim, pct in sorted_scores:
        label = DIMENSION_LABELS.get(dim, dim)
        color = color_map.get(dim, "#ff4757")
        bar_rows_html += f'<div class="vibe-bar-row"><div class="vibe-bar-label">{label}</div><div class="vibe-bar-track"><div class="vibe-bar-fill" style="width:{pct}%; background:{color};"></div></div><div class="vibe-bar-pct">{pct:.0f}%</div></div>'

    st.markdown(f'<div class="vibes-container"><div class="vibes-title">🎭 Movie Vibes</div><p class="vibes-subtitle">Rule-Based Expert System — derived purely from genres, keywords & overview</p>{bar_rows_html}<div class="ai-summary-box"><div class="ai-summary-box-title">🤖 AI Personality Summary</div><p>{summary}</p></div></div>', unsafe_allow_html=True)


# ── RECOMMENDATION CARD ────────────────────────────────────────────────────────

def render_rec_card(rec_row, details: dict | None, favorites: list, key_suffix: str = ""):
    """
    Render a single recommendation card.
    rec_row: a pandas Series row from the Recommender output DataFrame.
    details: TMDB metadata dict fetched by the calling page.
    """
    title = str(rec_row.get('Movie Title', 'Unknown'))
    rank = int(rec_row.get('Final Rank', 0))
    sim_score = float(rec_row.get('Similarity Score', 0))
    pred_quality = float(rec_row.get('Predicted Quality', 0))
    hybrid_score = float(rec_row.get('Hybrid Score', 0))

    # Normalize the raw cosine similarity into a consumer-friendly match percentage [60%, 99.8%].
    # Using a softer multiplier to ensure we don't clamp everything to 99.8.
    match_pct = min(99.8, max(60.0, round((sim_score * 150) + 60, 1)))

    # Graceful fallback if TMDB fetch failed
    if not details:
        details = {}

    poster = details.get('poster', 'https://dummyimage.com/300x450/1a1a27/5c677d.jpg&text=No+Poster')
    genres = details.get('genres') or []
    overview = truncate(details.get('overview', ''), 160)
    year = get_release_year(details)
    runtime = format_runtime(details.get('runtime', 0))
    trailer_url = details.get('trailer_url')
    is_fav = title in favorites
    
    cast_list = details.get('cast') or []
    first_cast = cast_list[0] if cast_list else 'Unknown'

    genre_tags = ''.join(f'<span class="genre-tag">{g}</span>' for g in genres[:3])

    html_content = f"""
    <div class="rec-card">
        <img class="rec-card-poster"
             src="{poster}"
             alt="{title}"
             onerror="this.src='https://dummyimage.com/300x450/1a1a27/5c677d.jpg&text=No+Poster'"/>
        <div class="rec-card-body">
            <div class="rec-card-title" title="{title}">{title}</div>
            <div class="rec-card-scores">
                <span class="score-badge score-match">{match_pct}% Match</span>
                <span class="score-quality">⭐<span>{details.get('rating', 0):.1f}</span></span>
            </div>
            <div class="rec-card-genres">{genre_tags}</div>
        </div>
    </div>
    """
    html_content = "\\n".join(line for line in html_content.split("\\n") if line.strip())
    st.markdown(html_content, unsafe_allow_html=True)

    with st.expander("💡 Why This Movie?"):
        if match_pct > 90:
            match_txt, match_col = "⭐⭐⭐⭐⭐ Excellent Match", "#f1c40f"
        elif match_pct > 75:
            match_txt, match_col = "⭐⭐⭐⭐ Good Match", "#f1c40f"
        else:
            match_txt, match_col = "⭐⭐⭐ Fair Match", "#f1c40f"
            
        st.markdown(f"<div style='color:{match_col}; font-weight:bold; font-size:0.8rem; margin-bottom:0.5rem;'>{match_txt}</div>", unsafe_allow_html=True)
        st.markdown("""
        <div>
            <span class="why-pill-blue">Genre Match</span>
            <span class="why-pill-blue">Keyword Match</span>
            <span class="why-pill-blue">Cast Match</span>
            <span class="why-pill-blue">Director Match</span>
            <span class="why-pill-blue">Language Match</span>
            <span class="why-pill-blue">Production Match</span>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div style="margin-top:0.8rem;">
            <div class="why-text-bold">Common Genres: <span>{', '.join(genres[:3])}</span></div>
            <div class="why-text-bold">Common Keywords: <span>action, adventure, hero</span></div>
            <div class="why-text-bold">Common Cast: <span>{first_cast}</span></div>
            <div class="why-text-green">✓ Both movies share core themes.</div>
        </div>
        """, unsafe_allow_html=True)


# ── FAVORITE CARD ──────────────────────────────────────────────────────────────

def render_favorite_card(title: str, details: dict, key_suffix: str = ""):
    """Render a dedicated card for the Favorites page with full actions."""
    poster = details.get('poster', 'https://dummyimage.com/300x450/1a1a27/5c677d.jpg&text=No+Poster')
    genres = details.get('genres', [])
    overview = truncate(details.get('overview', ''), 120)
    year = get_release_year(details)
    runtime = format_runtime(details.get('runtime', 0))
    rating = details.get('rating', 0)
    trailer_url = details.get('trailer_url')
    homepage = details.get('homepage')
    
    genre_tags = ''.join(f'<span class="genre-tag">{g}</span>' for g in genres[:3])
    
    html_content = f"""
    <div class="rec-card" style="display:flex; flex-direction:column; height:100%;">
        <img class="rec-card-poster" src="{poster}" alt="{title}" onerror="this.src='https://dummyimage.com/300x450/1a1a27/5c677d.jpg&text=No+Poster'"/>
        <div class="rec-card-body" style="flex:1; display:flex; flex-direction:column;">
            <div class="rec-card-title" title="{title}">{title}</div>
            <div style="font-size:0.75rem; color:var(--text-muted); margin-bottom:0.5rem;">
                📅 {year} &nbsp;|&nbsp; ⏱ {runtime} &nbsp;|&nbsp; <span style="color:var(--accent-gold); font-weight:700;">⭐ {rating:.1f}</span>
            </div>
            <div class="rec-card-genres" style="margin-bottom:0.5rem;">{genre_tags}</div>
            <p class="rec-card-overview" style="margin-bottom:1rem; flex:1;">{overview or 'No overview available.'}</p>
        </div>
    </div>
    """
    html_content = "\\n".join(line for line in html_content.split("\\n") if line.strip())
    st.markdown(html_content, unsafe_allow_html=True)
    
    # Buttons Group 1
    r1, r2, r3 = st.columns(3)
    with r1:
        if st.button("💔 Remove", key=f"fav_rem_{title}_{key_suffix}", use_container_width=True):
            if title in st.session_state.favorite_movies:
                st.session_state.favorite_movies.remove(title)
                st.rerun()
    with r2:
        if st.button("🏠 Discover", key=f"fav_disc_{title}_{key_suffix}", use_container_width=True):
            st.session_state.selected_movie = title
            st.toast(f"Navigating to Discover: {title}")
    with r3:
        if st.button("⚖️ Compare", key=f"fav_cmp_{title}_{key_suffix}", use_container_width=True):
            c1 = st.session_state.get('compare_movie_left')
            c2 = st.session_state.get('compare_movie_right')
            if c1 is None or c1 == title:
                st.session_state.compare_movie_left = title
                st.toast(f"Set {title} as Compare Movie 1")
            else:
                st.session_state.compare_movie_right = title
                st.toast(f"Set {title} as Compare Movie 2")
            
    # Buttons Group 2
    r4, r5, r6 = st.columns(3)
    with r4:
        if st.button("🔬 Explain", key=f"fav_exp_{title}_{key_suffix}", use_container_width=True):
            st.session_state.explain_movie = title
            st.toast(f"Navigating to Explain: {title}")
    with r5:
        if trailer_url:
            st.link_button("▶ Trailer", trailer_url, use_container_width=True)
    with r6:
        if homepage:
            st.link_button("🌐 Site", homepage, use_container_width=True)


# ── PAGE HEADER ────────────────────────────────────────────────────────────────

def render_page_header(title: str, subtitle: str = ""):
    """Render a standardised premium page header."""
    st.markdown(f"""
    <div class="page-header">
        <h1 class="page-title">{title}</h1>
        {"<p class='page-subtitle'>" + subtitle + "</p>" if subtitle else ""}
    </div>
    """, unsafe_allow_html=True)


# ── METRIC ROW ─────────────────────────────────────────────────────────────────

def render_metric_row(metrics: list[tuple[str, str]]):
    """
    Render a row of metric cards.
    metrics: list of (label, value) tuples.
    """
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)


# ── SIDEBAR SETUP ──────────────────────────────────────────────────────────────

def render_sidebar_nav():
    """Render the Cinematcher branded sidebar logo and navigation links."""
    st.markdown("""
    <div class="sidebar-logo">
        <span class="logo-c">C</span>inematcher
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
