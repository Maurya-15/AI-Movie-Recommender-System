import logging
import joblib
import pandas as pd
from src.config import SIMILARITY_MATRIX_PATH, MOVIES_PATH, CREDITS_PATH
from src.data_loader import load_and_prepare_data

logger = logging.getLogger(__name__)

class MovieNotFoundError(Exception):
    """Raised when a movie title cannot be found in the index."""
    pass

class SimilarityEngine:
    """
    Encapsulates the legacy Cosine Similarity matrix.
    Implements aggressive caching and deterministic movie title resolution.
    """
    _instance = None
    _similarity_matrix = None
    _movie_metadata = None

    def __new__(cls):
        # Implement Singleton caching to avoid repeated I/O latency
        if cls._instance is None:
            cls._instance = super(SimilarityEngine, cls).__new__(cls)
        return cls._instance

    def load(self) -> None:
        """Loads and caches the similarity matrix and index mapping."""
        if self._similarity_matrix is None:
            logger.info("Loading Cosine Similarity Matrix into memory...")
            try:
                self._similarity_matrix = joblib.load(SIMILARITY_MATRIX_PATH)
            except FileNotFoundError:
                logger.error(f"Matrix missing at {SIMILARITY_MATRIX_PATH}. Please ensure Phase 1 legacy components are built.")
                raise

        if self._movie_metadata is None:
            logger.info("Loading Movie Metadata mapping...")
            # Reuse Phase 1 loader to guarantee exact schema alignment for Stage 2 predictions
            X, _ = load_and_prepare_data(str(MOVIES_PATH), str(CREDITS_PATH))
            self._movie_metadata = X.copy()
            
            # Prepare robust lookup column (case-insensitive, trimmed)
            self._movie_metadata['sanitized_title'] = self._movie_metadata['title'].str.strip().str.lower()
            
            # Parse dates for deterministic duplicate resolution
            if 'release_date' in self._movie_metadata.columns:
                self._movie_metadata['release_date'] = pd.to_datetime(self._movie_metadata['release_date'], errors='coerce')

    def find_movie(self, title: str) -> pd.Series:
        """
        Locates a movie by title. Gracefully handles case, whitespace, and duplicates.
        """
        self.load()
        sanitized = title.strip().lower()
        matches = self._movie_metadata[self._movie_metadata['sanitized_title'] == sanitized]
        
        if matches.empty:
            raise MovieNotFoundError(f"Movie '{title}' could not be found in the database.")
            
        if len(matches) > 1:
            logger.info(f"Duplicate titles found for '{title}'. Resolving deterministically.")
            # Deterministic resolution: Most recent release date, fallback to lowest ID
            matches = matches.sort_values(by=['release_date', 'id'], ascending=[False, True])
            
        return matches.iloc[0]

    def get_similar_movies(self, movie_idx: int, top_n: int) -> pd.DataFrame:
        """
        Retrieves candidate movies strictly using the pre-computed cosine similarity matrix.
        Returns the raw metadata schema required for Phase 2 predictions.
        """
        self.load()
        
        # Retrieve similarities for the specific movie index
        sim_scores = list(enumerate(self._similarity_matrix[movie_idx]))
        
        # Sort descending by similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Slice top candidates, skipping the 0th element (which is the movie itself)
        top_scores = sim_scores[1:top_n+1]
        
        indices = [i[0] for i in top_scores]
        scores = [i[1] for i in top_scores]
        
        # Fetch original metadata for these indices
        results = self._movie_metadata.iloc[indices].copy()
        results['similarity_score'] = scores
        
        return results
