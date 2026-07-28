import os
import json
import joblib
import tempfile
import logging
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Any

logger = logging.getLogger(__name__)

class ExperimentTracker:
    """
    Tracks and serializes Machine Learning experiments and Ablation Studies.
    Generates unique IDs, ISO-8601 timestamps, and accurately measures model sizes.
    Features robust I/O error handling.
    """
    
    def __init__(self, artifacts_dir: str = 'artifacts'):
        self.artifacts_dir = artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)
        
        self.experiments = []
        self.ablation_results = []
        
        self.exp_json_path = os.path.join(self.artifacts_dir, 'experiment_logs.json')
        self.exp_csv_path = os.path.join(self.artifacts_dir, 'experiment_logs.csv')
        self.ablation_json_path = os.path.join(self.artifacts_dir, 'ablation_results.json')
        
        self.exp_counter = 1

    def _generate_exp_id(self, prefix: str) -> str:
        """Generates a sequential Experiment ID."""
        exp_id = f"EXP_{self.exp_counter:03d}_{prefix}"
        self.exp_counter += 1
        return exp_id

    def _get_timestamp(self) -> str:
        """Returns the current standard ISO-8601 timestamp."""
        return datetime.now(timezone.utc).isoformat()

    def measure_model_size(self, pipeline: Any) -> float:
        """
        Calculates the serialized pipeline size in Megabytes.
        Utilizes safe, cross-platform temporary files with guaranteed cleanup.
        """
        size_mb = 0.0
        try:
            # Create a secure cross-platform temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as tmp:
                temp_name = tmp.name
                
            # Dump the model
            joblib.dump(pipeline, temp_name)
            
            # Measure actual disk size
            size_mb = os.path.getsize(temp_name) / (1024 * 1024)
            
        except Exception as e:
            logger.error(f"Failed to measure model size: {e}")
            
        finally:
            # Unconditionally clean up the temporary file
            if 'temp_name' in locals() and os.path.exists(temp_name):
                try:
                    os.unlink(temp_name)
                except Exception as cleanup_error:
                    logger.error(f"Failed to delete temp model file: {cleanup_error}")
                    
        return round(size_mb, 4)

    def log_run(self, model_name: str, params: Dict[str, Any], test_rmse: float, 
                test_mae: float, test_r2: float, cv_mean: float, cv_std: float, 
                train_time: float, pred_time: float, pipeline: Any) -> None:
        """Logs standard candidate experiment metrics and writes safely to disk."""
        exp_id = self._generate_exp_id(model_name)
        timestamp = self._get_timestamp()
        model_size = self.measure_model_size(pipeline)
        
        record = {
            'Experiment_ID': exp_id,
            'Timestamp': timestamp,
            'Model': model_name,
            'Hyperparameters': params,  # Stored as a structured dictionary
            'Test_RMSE': round(test_rmse, 4),
            'Test_MAE': round(test_mae, 4),
            'Test_R2': round(test_r2, 4),
            'CV_Mean_RMSE': round(cv_mean, 4),
            'CV_Std_Dev': round(cv_std, 4),
            'Train_Time_s': round(train_time, 4),
            'Prediction_Time_s': round(pred_time, 6),
            'Model_Size_MB': model_size
        }
        
        self.experiments.append(record)
        self._flush_runs()
        logger.info(f"Successfully logged experiment: {exp_id}")

    def log_ablation(self, step_name: str, features: list, test_rmse: float) -> None:
        """Dedicated logger solely for Ablation Study metrics to maintain artifact separation."""
        record = {
            'Timestamp': self._get_timestamp(),
            'Ablation_Step': step_name,
            'Feature_Count': len(features),
            'Features_Used': features,
            'Test_RMSE': round(test_rmse, 4)
        }
        self.ablation_results.append(record)
        self._flush_ablation()
        logger.info(f"Successfully logged ablation step: {step_name}")

    def _flush_runs(self) -> None:
        """Safely serializes candidate experiment tracking files."""
        try:
            with open(self.exp_json_path, 'w') as f:
                json.dump(self.experiments, f, indent=4)
                
            # Pandas will naturally stringify the nested Hyperparameters dict for CSV output
            df = pd.DataFrame(self.experiments)
            df.to_csv(self.exp_csv_path, index=False)
        except Exception as e:
            logger.error(f"CRITICAL: Failed to serialize experiment logs: {e}")

    def _flush_ablation(self) -> None:
        """Safely serializes ablation study tracking file."""
        try:
            with open(self.ablation_json_path, 'w') as f:
                json.dump(self.ablation_results, f, indent=4)
        except Exception as e:
            logger.error(f"CRITICAL: Failed to serialize ablation logs: {e}")
