import logging
import shap
from typing import Any

logger = logging.getLogger(__name__)

class ExplainerFactory:
    """
    Dynamically inspects machine learning estimators and automatically 
    selects the most optimal SHAP explainer implementation.
    Caches the explainer instance to prevent redundant internal C++ initialization.
    """
    _cached_explainer = None
    _cached_estimator = None

    @classmethod
    def get_explainer(cls, estimator: Any, X_background: Any = None):
        """
        Instantiates and returns the appropriate SHAP Explainer.
        
        Args:
            estimator: The fitted Scikit-Learn (or external tree) model.
            X_background: Optional background dataset for fallback explainers.
            
        Returns:
            A fitted SHAP explainer object.
        """
        # Return cached explainer if the estimator instance hasn't changed
        if cls._cached_explainer is not None and cls._cached_estimator is estimator:
            return cls._cached_explainer

        logger.info(f"Initializing SHAP Explainer for estimator type: {type(estimator).__name__}")
        cls._cached_estimator = estimator

        try:
            # Optimal path: Natively support Tree-based models (RF, XGBoost, LightGBM, CatBoost)
            explainer = shap.TreeExplainer(estimator)
            logger.info("Successfully initialized shap.TreeExplainer.")
            cls._cached_explainer = explainer
            return explainer
        except Exception as e:
            logger.warning(f"TreeExplainer initialization failed: {e}. Falling back to default Explainer.")
            
        try:
            # Fallback path: Generic Explainer for unsupported or severely regularized models
            if X_background is not None:
                explainer = shap.Explainer(estimator, X_background)
            else:
                explainer = shap.Explainer(estimator)
            logger.info("Successfully initialized fallback shap.Explainer.")
            cls._cached_explainer = explainer
            return explainer
        except Exception as e:
            logger.error(f"CRITICAL: Failed to initialize any SHAP explainer: {e}")
            raise
