import logging
import pandas as pd
from src.config import SIMILARITY_WEIGHT, QUALITY_WEIGHT

logger = logging.getLogger(__name__)

class HybridRanker:
    """
    Pure mathematical ranking module. 
    Applies fixed global normalization and outputs deterministic descending ranks.
    """
    
    @staticmethod
    def rank(similarity_scores: pd.Series, predicted_quality: pd.Series) -> pd.DataFrame:
        """
        Normalizes scores and applies the approved weighted hybrid formula.
        
        Args:
            similarity_scores (pd.Series): Raw cosine similarity (bound [0, 1]).
            predicted_quality (pd.Series): Phase 2 ML predictions (IMDb weighted, bound [0, 10]).
            
        Returns:
            pd.DataFrame: A descending sorted DataFrame containing hybrid scores.
        """
        logger.info("Normalizing predictions and computing Hybrid Scores...")
        
        # Fixed Global Normalization (prevents request-dependent score fluctuations)
        normalized_quality = predicted_quality / 10.0
        
        # Apply the central configuration weights
        hybrid_scores = (SIMILARITY_WEIGHT * similarity_scores) + (QUALITY_WEIGHT * normalized_quality)
        
        results_df = pd.DataFrame({
            'Similarity Score': similarity_scores,
            'Predicted Quality': predicted_quality,
            'Normalized Quality': normalized_quality,
            'Hybrid Score': hybrid_scores
        })
        
        # Sort definitively descending by hybrid score
        return results_df.sort_values(by='Hybrid Score', ascending=False)
