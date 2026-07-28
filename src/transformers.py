import ast
import logging
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)

def safe_extract(val, extraction_type: str):
    """
    Safely evaluate JSON strings and extract specific elements.
    Defensively handles TypeErrors, KeyErrors, IndexErrors, and malformed JSON.
    Assumptions:
      - Genre: The primary genre is the first object in the array.
      - Studio: The primary production company is the first object in the array.
      - Director: The first crew member with job=='Director'.
    """
    if pd.isna(val) or not isinstance(val, str):
        return np.nan
        
    try:
        data = ast.literal_eval(val)
        if not isinstance(data, list) or len(data) == 0:
            return np.nan
            
        if extraction_type == 'genre':
            return data[0]['name'] if isinstance(data[0], dict) and 'name' in data[0] else np.nan
            
        elif extraction_type == 'studio':
            return data[0]['name'] if isinstance(data[0], dict) and 'name' in data[0] else np.nan
            
        elif extraction_type == 'director':
            for job in data:
                if isinstance(job, dict) and job.get('job') == 'Director':
                    return job.get('name')
            return np.nan
            
    except (ValueError, SyntaxError, TypeError, KeyError, IndexError) as e:
        logger.debug(f"JSON extraction failed for type {extraction_type}. Error: {e}")
        return np.nan

class MovieMetadataExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts core metadata strings from stringified JSON columns:
    genres, production_companies, and crew (director).
    Automatically drops the source columns only after all features have been successfully created.
    """
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        columns_to_drop = []
        
        if 'genres' in X_out.columns:
            X_out['primary_genre'] = X_out['genres'].apply(lambda x: safe_extract(x, 'genre'))
            columns_to_drop.append('genres')
            
        if 'production_companies' in X_out.columns:
            X_out['primary_studio'] = X_out['production_companies'].apply(lambda x: safe_extract(x, 'studio'))
            columns_to_drop.append('production_companies')
            
        if 'crew' in X_out.columns:
            X_out['director'] = X_out['crew'].apply(lambda x: safe_extract(x, 'director'))
            columns_to_drop.append('crew')
            
        # Drop only after successful creation of all engineered features
        X_out = X_out.drop(columns=columns_to_drop, errors='ignore')
        return X_out

class DateExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts year and month from the release_date column.
    Automatically drops the source column after successful extraction.
    """
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        if 'release_date' in X_out.columns:
            # Convert to datetime safely
            dates = pd.to_datetime(X_out['release_date'], errors='coerce')
            X_out['release_year'] = dates.dt.year
            X_out['release_month'] = dates.dt.month
            
            # Drop only after successful creation
            X_out = X_out.drop(columns=['release_date'], errors='ignore')
            
        return X_out
