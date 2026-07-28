"""
Phase 2, Phase 3, & Phase 4 Central Configuration.
Stores reproducible random seeds, cross-validation parameters, hyperparameter 
search spaces, hybrid recommendation weights, and XAI thresholds.
"""
from pathlib import Path

# ==========================================
# PHASE 2 EXPERIMENT CONSTANTS
# ==========================================
RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
RANDOM_SEARCH_ITER = 5

PARAM_GRIDS = {
    'DecisionTree': {
        'model__max_depth': [None, 5, 10, 20, 30],
        'model__min_samples_split': [2, 5, 10, 20],
        'model__min_samples_leaf': [1, 2, 5, 10],
        'model__max_features': [None, 'sqrt', 'log2']
    },
    'RandomForest': {
        'model__n_estimators': [100, 200, 300, 500],
        'model__max_depth': [None, 10, 20, 30],
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf': [1, 2, 5],
        'model__max_features': [1.0, 'sqrt', 'log2']
    },
    'ExtraTrees': {
        'model__n_estimators': [100, 200, 300, 500],
        'model__max_depth': [None, 10, 20, 30],
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf': [1, 2, 5],
        'model__max_features': [1.0, 'sqrt', 'log2']
    },
    'GradientBoosting': {
        'model__n_estimators': [100, 200, 300],
        'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'model__max_depth': [3, 5, 7, 10]
    },
    'XGBoost': {
        'model__n_estimators': [100, 200, 300],
        'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'model__max_depth': [3, 5, 7, 10]
    },
    'LightGBM': {
        'model__n_estimators': [100, 200, 300],
        'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'model__num_leaves': [31, 50, 100]
    },
    'CatBoost': {
        'model__iterations': [100, 200, 300],
        'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'model__depth': [4, 6, 8, 10]
    }
}

# ==========================================
# PHASE 3 HYBRID RECOMMENDATION CONSTANTS
# ==========================================
SIMILARITY_WEIGHT = 0.60
QUALITY_WEIGHT = 0.40
DEFAULT_TOP_N = 10
CANDIDATE_POOL_SIZE = 50

# ==========================================
# PHASE 4 EXPLAINABLE AI CONSTANTS
# ==========================================
TOP_EXPLANATION_FEATURES = 5

# Data and Artifact Paths
MOVIES_PATH = Path('tmdb_5000_movies.csv')
CREDITS_PATH = Path('tmdb_5000_credits.csv')
PHASE_2_MODEL_PATH = Path('artifacts/best_model_pipeline.pkl')
SIMILARITY_MATRIX_PATH = Path('artifacts/cosine_sim.pkl')
MOVIE_INDEX_PATH = Path('artifacts/movie_index.csv') # Only used if pre-saving index

# Startup Validation
if CANDIDATE_POOL_SIZE < DEFAULT_TOP_N:
    raise ValueError("Configuration Error: CANDIDATE_POOL_SIZE must be greater than or equal to DEFAULT_TOP_N.")
