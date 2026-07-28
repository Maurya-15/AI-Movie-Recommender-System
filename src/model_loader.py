import logging
import joblib
import pandas as pd
import numpy as np
from src.config import PHASE_2_MODEL_PATH

logger = logging.getLogger(__name__)

class ModelLoader:
    """
    Singleton mechanism to strictly cache the trained Phase 2 Machine Learning pipeline.
    Guarantees zero retraining, zero fitting, and prevents redundant disk I/O.
    """
    _instance = None
    _pipeline = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def load_model(self) -> None:
        """Deserializes the Scikit-Learn Pipeline from disk into memory exactly once."""
        if self._pipeline is None:
            logger.info(f"Loading trained Phase 2 ML Pipeline from {PHASE_2_MODEL_PATH}...")
            try:
                self._pipeline = joblib.load(PHASE_2_MODEL_PATH)
            except FileNotFoundError:
                logger.error("Phase 2 Model Pipeline not found. Ensure Phase 2 is completed before running Phase 3.")
                raise

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Executes inference using the cached pipeline.
        Data schema must match the Phase 1 preprocessing expectations.
        """
        self.load_model()
        return self._pipeline.predict(X)
