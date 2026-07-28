import logging
import numpy as np
from typing import Dict, List, Any
from src.config import TOP_EXPLANATION_FEATURES

logger = logging.getLogger(__name__)

class ExplanationFormatter:
    """
    Pure formatting utility. Translates raw SHAP numpy arrays into mathematically 
    structured, UI-agnostic Python dictionaries. Dynamically truncates features 
    using TOP_EXPLANATION_FEATURES.
    """
    
    @staticmethod
    def format_local(base_value: float, predicted_quality: float, 
                     shap_values: np.ndarray, feature_names: List[str], 
                     feature_values: np.ndarray) -> Dict[str, Any]:
        """
        Formats a LOCAL single-movie explanation into detailed triplets.
        """
        logger.debug("Formatting local SHAP explanation payload...")
        
        # Combine arrays into a structured list of triplets
        contributions = []
        for name, val, shap_contrib in zip(feature_names, feature_values, shap_values):
            # Ignore zero-contribution features immediately to save overhead
            if shap_contrib != 0:
                contributions.append({
                    'Feature Name': name,
                    'Feature Value': val,
                    'SHAP Contribution': float(shap_contrib)
                })
            
        # Segregate by mathematical driver
        positives = [c for c in contributions if c['SHAP Contribution'] > 0]
        negatives = [c for c in contributions if c['SHAP Contribution'] < 0]
        
        # Sort descending by absolute mathematical magnitude
        positives = sorted(positives, key=lambda x: x['SHAP Contribution'], reverse=True)
        negatives = sorted(negatives, key=lambda x: abs(x['SHAP Contribution']), reverse=True)
        
        # Truncate lists strictly using central configuration
        positives = positives[:TOP_EXPLANATION_FEATURES]
        negatives = negatives[:TOP_EXPLANATION_FEATURES]
        
        return {
            'Predicted Quality': float(predicted_quality),
            'Base Value': float(base_value),
            'Top Positive Features': positives,
            'Top Negative Features': negatives
        }

    @staticmethod
    def format_global(mean_abs_shap: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        """
        Formats GLOBAL dataset-wide feature importance using Mean Absolute SHAP values.
        """
        logger.debug("Formatting global SHAP explanation payload...")
        
        contributions = []
        for name, magnitude in zip(feature_names, mean_abs_shap):
            contributions.append({
                'Feature Name': name,
                'Mean Absolute SHAP Importance': float(magnitude)
            })
            
        # Sort descending by global importance magnitude
        contributions = sorted(contributions, key=lambda x: x['Mean Absolute SHAP Importance'], reverse=True)
        
        # Truncate lists strictly using central configuration
        contributions = contributions[:TOP_EXPLANATION_FEATURES]
        
        return {
            'Global Feature Importance': contributions
        }
