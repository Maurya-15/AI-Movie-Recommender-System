# Cinematcher: Comprehensive Project Architecture

This document provides a highly detailed, file-by-file breakdown of the Cinematcher platform. The architecture is cleanly separated into a **Frontend (UI/UX)** layer built with Streamlit and custom HTML/CSS, and a **Backend (Machine Learning)** layer built with Python, Pandas, Scikit-Learn, and SHAP.

---

## 1. The Root Directory (The Core)

The root folder contains the main entry point, core logic modules, and the raw datasets.

*   **`app.py`** 
    *   **Purpose:** The main entry point of the application. This acts as the "Discover" homepage.
    *   **Details:** It handles user input (searching for a movie), fetches the movie's details via TMDB, displays the massive Hero Card at the top, calculates the "Movie Vibes", and then triggers the `Recommender` class to fetch and display the 5-column grid of hybrid recommendations.
*   **`tmdb.py`**
    *   **Purpose:** The external API integration layer.
    *   **Details:** Connects to The Movie Database (TMDB) API v3. It handles network requests to fetch high-resolution posters, YouTube trailer links, cast lists, and expanded descriptions. It includes functions like `fetch_movie_details_v3()` and parallel fetching logic to speed up load times for large grids.
*   **`personality.py`**
    *   **Purpose:** The "Movie Vibes" engine.
    *   **Details:** A rule-based expert system. It takes a movie's genres and keywords and maps them against predefined dictionaries to calculate scores across 6 dimensions: Action, Emotion, Intelligence, Humor, Darkness, and Magic. It also contains the Plotly logic to draw the radar charts and progress bars.
*   **`analytics.py`**
    *   **Purpose:** High-level analytics renderer.
    *   **Details:** Contains helper functions to calculate and render the top-level metric cards (Total Movies, Average Runtime, Global Box Office) used in the Analytics page.
*   **`ai_verdict.py`**
    *   **Purpose:** Compare page logic.
    *   **Details:** A fun, rule-based logic script that looks at two movies being compared (their budgets, ratings, release years, runtimes) and generates a textual "AI Verdict" deciding which movie wins in a head-to-head battle.
*   **Datasets & Pickles**
    *   **`tmdb_5000_movies.csv` / `tmdb_5000_credits.csv`:** The raw local database of 5,000 movies containing budgets, revenues, cast, and crew.
    *   **`movie_list.pkl`:** A serialized pandas DataFrame for ultra-fast loading into RAM.
    *   **`similarity.pkl`:** A massive pre-computed Cosine Similarity matrix (TF-IDF applied to genres/keywords) used to instantly find how mathematically related two movies are.

---

## 2. The `pages/` Directory (Streamlit Multi-Page App)

Streamlit uses the `pages/` folder to create the sidebar navigation automatically.

*   **`1_Compare.py`**
    *   **Purpose:** The Head-to-Head tool.
    *   **Details:** Allows the user to select two movies. It places them side-by-side to compare their financial stats, TMDB ratings, runtime, and renders two side-by-side "Movie Vibe" radar charts to visually contrast their themes.
*   **`2_Analytics.py`**
    *   **Purpose:** Data visualization dashboard.
    *   **Details:** Uses Plotly Express to render interactive charts analyzing the entire 5,000 movie dataset (e.g., Budget vs. Revenue scatter plots, Genre Distribution pie charts).
*   **`3_Favorites.py`**
    *   **Purpose:** User Watchlist.
    *   **Details:** Reads from Streamlit's `session_state` to track which movies the user has clicked the "Fav" (❤️) button on, displaying them in a grid so they can keep track of what they want to watch.
*   **`4_Explain.py`**
    *   **Purpose:** Explainable AI (XAI) Transparency.
    *   **Details:** Dedicated to showing *why* the AI makes decisions. It interfaces with the backend explainer to render SHAP (SHapley Additive exPlanations) waterfall charts showing exactly which features (like high budget or specific genres) pushed a movie's predicted quality score up or down.
*   **`5_Model_Performance.py`**
    *   **Purpose:** Technical ML metrics.
    *   **Details:** A read-only dashboard that shows the historical training logs (Mean Absolute Error, R² scores, Feature Importance) of the Machine Learning models used in Phase 2 of the pipeline.

---

## 3. The `src/` Directory (The Machine Learning Backend)

This folder contains all the heavy mathematical and algorithmic logic. The frontend is strictly forbidden from doing math; it only calls these scripts.

*   **`config.py`**
    *   **Purpose:** Centralized settings.
    *   **Details:** Stores API keys, file paths to the datasets, and critical tuning weights (like `SIMILARITY_WEIGHT = 0.5` and `QUALITY_WEIGHT = 0.5` which dictate how the hybrid engine balances relevance vs. quality).
*   **`data_loader.py`**
    *   **Purpose:** Data cleaning.
    *   **Details:** Merges the movies and credits CSVs, handles missing values (NaNs), and parses stringified JSON arrays (like converting `[{"name": "Action"}]` into a simple `["Action"]` list).
*   **`similarity_engine.py`**
    *   **Purpose:** Phase 1 of Recommendations (Relevance).
    *   **Details:** Loads the `similarity.pkl` matrix. When given a movie, it looks up its index, finds the vector array, sorts it, and returns the top 30 most mathematically similar movies based on NLP text analysis.
*   **`hybrid_ranker.py`**
    *   **Purpose:** Phase 3 of Recommendations (The Final Rank).
    *   **Details:** Takes the list of 30 highly similar movies, takes their ML Predicted Quality score, normalizes both scores to be between 0 and 1, and multiplies them by the weights defined in `config.py` to generate the final `hybrid_score` used to sort the UI grid.
*   **`recommender.py`**
    *   **Purpose:** The Conductor/Orchestrator.
    *   **Details:** This is the main class the frontend talks to. It calls the `SimilarityEngine` to get candidates, passes them to the ML model for quality prediction, passes the results to the `HybridRanker` to sort them, and returns the final top 10 list to `app.py`.
*   **`explainer.py` & `explanation_formatter.py`**
    *   **Purpose:** SHAP Model Explanation.
    *   **Details:** Uses the `shap` Python library to tear open the "black box" of the ML model, calculating the exact numerical impact every single feature had on a specific movie's predicted score, formatting it into JSON payloads for `4_Explain.py`.
*   **`model_loader.py`**
    *   **Purpose:** Memory Management (Singleton).
    *   **Details:** Ensures that massive files (like the 180MB similarity matrix) are only loaded into RAM *exactly once* during server startup, preventing the app from crashing due to memory leaks on page refreshes.
*   **`model_trainer.py`**
    *   **Purpose:** Offline ML Training.
    *   **Details:** A standalone script used by the developer (not the web app) to train the Random Forest / XGBoost regressors on the dataset to predict IMDb/TMDB vote averages, saving the trained models as `.pkl` files.

---

## 4. The `utils/` Directory (Frontend UI Helpers)

*   **`ui_components.py`**
    *   **Purpose:** The Visual Engine.
    *   **Details:** The largest frontend file. It contains all the Python functions that generate raw HTML strings. Functions like `render_rec_card()` build the intricate 5-column recommendation cards, handling missing posters, rendering the green/gold star icons, and injecting the "Why This Movie" expanders.
*   **`movie_helpers.py`**
    *   **Purpose:** Simple Data Lookups.
    *   **Details:** Provides fast dictionary lookups. If the UI only has the title "Avatar", it uses this file to instantly look up the corresponding TMDB ID to make API calls, without doing expensive dataframe searches.

---

## 5. The `assets/` Directory

*   **`styles.css`**
    *   **Purpose:** The aesthetic soul of the app.
    *   **Details:** A massive vanilla CSS file. Streamlit normally looks very basic and white/grey. This file uses advanced CSS selectors to override Streamlit's defaults, injecting a `#0f171e` dark theme, neon gradients, glassmorphism (translucent backgrounds with blur), layout grids, and smooth hover micro-animations to give it a premium Netflix/Hulu feel.
