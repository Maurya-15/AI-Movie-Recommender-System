import logging
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

from src.transformers import MovieMetadataExtractor, DateExtractor

logger = logging.getLogger(__name__)

def build_preprocessing_pipeline() -> Pipeline:
    """
    Builds the complete Scikit-Learn preprocessing pipeline for Tree-Based models.
    
    Returns:
        Pipeline: Reusable Scikit-Learn Pipeline for both training and inference.
    """
    logger.info("Constructing preprocessing pipeline...")
    
    # 1. Numerical Pipeline
    # Using 'budget', 'runtime', 'release_year', 'release_month'
    numeric_features = ['budget', 'runtime', 'release_year', 'release_month']
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])
    
    # 2. Categorical Pipeline
    # Extracting these via custom transformers prior to this step
    categorical_features = ['primary_genre', 'director', 'primary_studio', 'original_language']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        # Robustly handle unknown categories in test/inference sets by assigning -1
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    
    # Assemble ColumnTransformer
    # The remainder='drop' parameter automatically discards all unneeded raw features
    # such as overview, homepage, title, id, preventing target leakage and feature bloat.
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )
    
    # Construct Final Pipeline
    final_pipeline = Pipeline(steps=[
        ('metadata_extractor', MovieMetadataExtractor()),
        ('date_extractor', DateExtractor()),
        ('preprocessor', preprocessor)
    ])
    
    logger.info("Pipeline construction complete.")
    return final_pipeline
