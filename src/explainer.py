import logging
import pandas as pd
import numpy as np
from typing import Dict, Any
import sklearn

from src.model_loader import ModelLoader
from src.explainer_factory import ExplainerFactory
from src.explanation_formatter import ExplanationFormatter

# Use config_context blocks instead of global set_config to avoid
# config state being overridden by other modules at runtime.

logger = logging.getLogger(__name__)

class MovieQualityExplainer:
    """
    Main orchestration class for Phase 4 Explainable AI (XAI).
    Safely intercepts the Phase 2 pipeline, generates SHAP values, and delegates formatting.
    """
    def __init__(self):
        self.model_loader = ModelLoader()
        
    def _get_pipeline_components(self):
        """Safely loads and destructs the cached ML pipeline into its core stages."""
        self.model_loader.load_model()
        pipeline = self.model_loader._pipeline
        
        try:
            preprocessing_stage = pipeline.named_steps['preprocessing']
            estimator = pipeline.named_steps['model']
        except KeyError as e:
            logger.error(f"Pipeline schema mismatch. Expected 'preprocessing' and 'model' steps. Error: {e}")
            raise
            
        return preprocessing_stage, estimator

    def _transform_to_dataframe(self, preprocessing_stage, X_raw: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms raw input and guarantees a named DataFrame output regardless of
        the sklearn transform_output config or how the pipeline was fitted.
        Extracts feature names directly from the fitted ColumnTransformer.
        """
        # Run the full preprocessing pipeline
        X_array = preprocessing_stage.transform(X_raw)
        
        # Extract the fitted ColumnTransformer (last step in the preprocessing pipeline)
        col_transformer = preprocessing_stage.named_steps['preprocessor']
        
        # get_feature_names_out() is available in sklearn >= 1.0 and returns
        # names like 'num__budget', 'cat__director' from the ColumnTransformer
        feature_names = list(col_transformer.get_feature_names_out())
        
        # Wrap in a DataFrame — handles both numpy array and existing DataFrame output
        if isinstance(X_array, pd.DataFrame):
            X_array.columns = feature_names
            return X_array
        return pd.DataFrame(X_array, columns=feature_names)

    def explain_local(self, movie_metadata: pd.DataFrame) -> Dict[str, Any]:
        """
        Explains exactly why a single movie received its predicted score.
        
        Args:
            movie_metadata (pd.DataFrame): Raw metadata for a single movie.
        Returns:
            Dict: Structured explanation payload.
        """
        logger.info("Initiating local XAI explanation generation...")
        
        preprocessing, estimator = self._get_pipeline_components()
        
        # 1. Transform raw input into a named DataFrame (immune to sklearn config state)
        X_processed = self._transform_to_dataframe(preprocessing, movie_metadata)
        
        # 2. Extract dynamic feature names and values perfectly matched to the matrix
        feature_names = list(X_processed.columns)
        feature_values = X_processed.iloc[0].values
        
        # 3. Execute final model prediction
        predicted_quality = estimator.predict(X_processed)[0]
        
        # 4. Generate Shapley Values
        explainer = ExplainerFactory.get_explainer(estimator, X_background=X_processed)
        shap_obj = explainer(X_processed)
        
        # 5. Safe Array Extraction (handling SHAP versioning/API differences)
        shap_values = shap_obj.values[0]
        base_value = shap_obj.base_values[0]
        
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[0]
        
        # 6. Delegate to pure Formatter
        return ExplanationFormatter.format_local(
            base_value=base_value,
            predicted_quality=predicted_quality,
            shap_values=shap_values,
            feature_names=feature_names,
            feature_values=feature_values
        )

    def explain_global(self, dataset: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculates global dataset-wide structural feature importance using Mean Absolute SHAP.
        
        Args:
            dataset (pd.DataFrame): Raw metadata for thousands of movies.
        Returns:
            Dict: Structured global importance payload.
        """
        logger.info(f"Initiating global XAI explanation generation across {len(dataset)} rows...")
        
        preprocessing, estimator = self._get_pipeline_components()
        
        # Transform massive dataset into a named DataFrame (immune to sklearn config state)
        X_processed = self._transform_to_dataframe(preprocessing, dataset)
        feature_names = list(X_processed.columns)
        
        explainer = ExplainerFactory.get_explainer(estimator, X_background=X_processed)
        shap_obj = explainer(X_processed)
        
        # Calculate Mean Absolute SHAP for every column across all rows
        shap_values_matrix = shap_obj.values
        mean_abs_shap = np.abs(shap_values_matrix).mean(axis=0)
        
        return ExplanationFormatter.format_global(
            mean_abs_shap=mean_abs_shap,
            feature_names=feature_names
        )
