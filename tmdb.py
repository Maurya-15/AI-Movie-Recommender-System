import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st

TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
BASE_URL = "https://api.themoviedb.org/3"
FALLBACK_POSTER = "https://dummyimage.com/500x750/1a242f/9ba4b5.jpg&text=No+Poster"


def _make_session():
    """Create a requests session with automatic retry logic built into the HTTP adapter."""
    session = requests.Session()
    retry_strategy = Retry(
        total=4,
        backoff_factor=0.5,               # 0.5s, 1s, 2s, 4s between retries
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_movie_details_v3(movie_id: int) -> dict:
    """
    Fetch and parse complete movie details from TMDB.
    Uses a session with built-in retry adapters for maximum reliability.
    Caches successful results for 24 hours.
    """
    url = (f"{BASE_URL}/movie/{movie_id}"
           f"?api_key={TMDB_API_KEY}"
           f"&language=en-US"
           f"&append_to_response=credits,videos,keywords")
    try:
        time.sleep(0.25)  # Gentle throttle — 4 requests/second max
        session = _make_session()
        response = session.get(url, timeout=8)
        
        if response.status_code == 404:
            # Movie not in TMDB — return graceful placeholder
            return {"poster": FALLBACK_POSTER, "title": "Unknown",
                    "genres": [], "keywords": [], "cast": [], "director": "Unknown",
                    "rating": 0, "vote_count": 0, "runtime": 0,
                    "release_date": "", "language": "N/A", "overview": "",
                    "tagline": "", "production_companies": [], "trailer_url": None}
        
        response.raise_for_status()
        data = response.json()

        # Poster
        poster_path = data.get("poster_path")
        poster_url = (f"https://image.tmdb.org/t/p/w500{poster_path}"
                      if poster_path else FALLBACK_POSTER)

        # Trailer
        videos = data.get("videos", {}).get("results", [])
        trailer_url = None
        for v in videos:
            if v.get("type") == "Trailer" and v.get("site") == "YouTube":
                trailer_url = f"https://www.youtube.com/watch?v={v['key']}"
                break

        # Director
        crew = data.get("credits", {}).get("crew", [])
        director = next(
            (c["name"] for c in crew if c.get("job") == "Director"), "Unknown"
        )

        # Top 3 Cast
        cast = data.get("credits", {}).get("cast", [])
        top_cast = [c["name"] for c in cast[:3]]

        # Keywords
        keywords_raw = data.get("keywords", {}).get("keywords", [])
        keywords = [k["name"] for k in keywords_raw]

        return {
            "title": data.get("title", "Unknown"),
            "poster": poster_url,
            "tagline": data.get("tagline", ""),
            "overview": data.get("overview", "No overview available."),
            "genres": [g["name"] for g in data.get("genres", [])],
            "keywords": keywords,
            "runtime": data.get("runtime", 0),
            "release_date": data.get("release_date", ""),
            "language": data.get("original_language", "").upper(),
            "rating": data.get("vote_average", 0),
            "vote_count": data.get("vote_count", 0),
            "popularity": data.get("popularity", 0),
            "status": data.get("status", ""),
            "director": director,
            "cast": top_cast,
            "production_companies": [p["name"] for p in data.get("production_companies", [])],
            "trailer_url": trailer_url,
        }

    except Exception as e:
        # Return a safe fallback — never crash the UI
        return {"poster": FALLBACK_POSTER, "title": "Unknown", "error": str(e),
                "genres": [], "keywords": [], "cast": [], "director": "Unknown",
                "rating": 0, "vote_count": 0, "runtime": 0,
                "release_date": "", "language": "N/A", "overview": "",
                "tagline": "", "production_companies": [], "trailer_url": None}


def fetch_multiple_details_parallel(movie_ids: list) -> list:
    """Fetch details for multiple movies sequentially to bypass strict TMDB rate limits."""
    results = {}
    for mid in movie_ids:
        try:
            results[mid] = fetch_movie_details_v3(mid)
        except Exception:
            results[mid] = {"poster": FALLBACK_POSTER, "title": "Unknown",
                            "genres": [], "keywords": [], "cast": [],
                            "director": "Unknown", "rating": 0,
                            "vote_count": 0, "runtime": 0,
                            "release_date": "", "language": "N/A",
                            "overview": "", "tagline": "",
                            "production_companies": [], "trailer_url": None}
    return [results[mid] for mid in movie_ids]
