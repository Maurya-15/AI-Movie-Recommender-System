import logging
import pandas as pd
from typing import Tuple, List

logger = logging.getLogger(__name__)

# Essential columns required for the ML pipeline
REQUIRED_MOVIE_COLUMNS = [
    'id', 'budget', 'genres', 'original_language', 
    'production_companies', 'release_date', 'runtime', 
    'vote_average', 'vote_count', 'popularity', 'revenue'
]
REQUIRED_CREDITS_COLUMNS = ['movie_id', 'cast', 'crew']
FORBIDDEN_FEATURES = ['vote_average', 'vote_count', 'popularity', 'revenue']

def validate_schema(df: pd.DataFrame, required_columns: List[str], dataset_name: str) -> None:
    """
    Validates that all required columns are present in the DataFrame.
    Fails early if any are missing.
    """
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Schema Validation Failed for {dataset_name}. Missing columns: {missing}")

def load_and_prepare_data(movies_path: str, credits_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Loads TMDB datasets, merges them strictly 1:1, computes the IMDb Weighted Rating,
    and removes all target-leaking forbidden features.
    
    Args:
        movies_path (str): Path to the movies CSV.
        credits_path (str): Path to the credits CSV.
        
    Returns:
        Tuple[pd.DataFrame, pd.Series]: The cleaned feature matrix X and the target vector y.
    """
    logger.info("Loading TMDB datasets...")
    try:
        movies_df = pd.read_csv(movies_path)
        credits_df = pd.read_csv(credits_path)
    except FileNotFoundError as e:
        logger.error(f"Failed to load datasets: {e}")
        raise

    logger.info("Validating schemas...")
    validate_schema(movies_df, REQUIRED_MOVIE_COLUMNS, "Movies Dataset")
    validate_schema(credits_df, REQUIRED_CREDITS_COLUMNS, "Credits Dataset")

    logger.info("Merging datasets...")
    # Ensure ID columns align for merging
    if 'movie_id' in credits_df.columns:
        credits_df = credits_df.rename(columns={'movie_id': 'id'})
        
    # Drop duplicate title from credits to prevent title_x / title_y renaming during merge
    if 'title' in credits_df.columns:
        credits_df = credits_df.drop(columns=['title'])
        
    # Strictly validate a 1:1 relationship to catch duplicates or corruption
    try:
        df = movies_df.merge(credits_df, on='id', validate="one_to_one")
    except pd.errors.MergeError as e:
        logger.error(f"Merge validation failed: {e}")
        raise ValueError(f"Failed to merge datasets: {e}")
    
    logger.info("Computing IMDb Weighted Rating target...")
    v = df['vote_count']
    R = df['vote_average']
    C = R.mean()
    m = v.quantile(0.90)
    
    # Calculate target
    df['imdb_weighted_rating'] = (v / (v + m) * R) + (m / (v + m) * C)
    y = df['imdb_weighted_rating']
    
    logger.info("Removing forbidden features to prevent target leakage...")
    columns_to_drop = [col for col in FORBIDDEN_FEATURES if col in df.columns]
    
    # Additionally drop the calculated target from the feature matrix
    if 'imdb_weighted_rating' in df.columns:
        columns_to_drop.append('imdb_weighted_rating')
    
    X = df.drop(columns=columns_to_drop, errors='ignore')
    
    logger.info(f"Data preparation complete. X shape: {X.shape}, y shape: {y.shape}")
    return X, y
