import logging
import pandas as pd
from src.similarity_engine import SimilarityEngine
from src.model_loader import ModelLoader
from src.hybrid_ranker import HybridRanker
from src.config import DEFAULT_TOP_N, CANDIDATE_POOL_SIZE

logger = logging.getLogger(__name__)

class Recommender:
    """
    Main orchestration layer for the Phase 3 Hybrid Recommendation Engine.
    Coordinates candidate retrieval, quality prediction, and final ranking.
    """
    def __init__(self):
        # Initialize singletons to aggressively cache models and matrices
        self.similarity_engine = SimilarityEngine()
        self.model_loader = ModelLoader()
        self.hybrid_ranker = HybridRanker()
        
    def recommend(self, movie_title: str, top_n: int = DEFAULT_TOP_N) -> pd.DataFrame:
        """
        Executes the complete Phase 3 workflow to generate recommendations.
        """
        logger.info(f"Initiating Hybrid Recommendation request for: '{movie_title}' (Top-{top_n})")
        
        # 1. Input Validation & Lookup
        target_movie = self.similarity_engine.find_movie(movie_title)
        movie_idx = target_movie.name  # Extract pandas index for similarity lookup
        logger.info(f"Resolved input to TMDB ID {target_movie.get('id', 'Unknown')}: '{target_movie.get('title', movie_title)}'")
        
        # 2. Stage 1: Similarity Candidate Retrieval
        candidates_df = self.similarity_engine.get_similar_movies(movie_idx, top_n=CANDIDATE_POOL_SIZE)
        
        # 3. Stage 2: Machine Learning Prediction
        # Drop operational columns before passing to the ML pipeline to prevent schema errors
        X_predict = candidates_df.drop(columns=['similarity_score', 'sanitized_title'], errors='ignore')
        
        predicted_quality = self.model_loader.predict(X_predict)
        
        # 4. Stage 3: Hybrid Ranking
        sim_scores = candidates_df['similarity_score']
        qual_scores = pd.Series(predicted_quality, index=candidates_df.index)
        
        ranked_df = self.hybrid_ranker.rank(sim_scores, qual_scores)
        
        # 5. Output Formatting
        # Slice the requested Top N
        final_subset = ranked_df.head(top_n)
        
        # Hydrate the results with the movie titles from the candidate pool
        final_table = pd.DataFrame({
            'Movie Title': candidates_df.loc[final_subset.index, 'title'],
            'Similarity Score': final_subset['Similarity Score'].round(4),
            'Predicted Quality': final_subset['Predicted Quality'].round(2),
            'Hybrid Score': final_subset['Hybrid Score'].round(4)
        })
        
        # Assign formal 1 to N ranking
        final_table['Final Rank'] = range(1, len(final_table) + 1)
        
        logger.info("Recommendation successfully generated.")
        return final_table.reset_index(drop=True)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    # Example usage:
    # recommender = Recommender()
    # results = recommender.recommend("The Dark Knight", top_n=5)
    # print(results)
