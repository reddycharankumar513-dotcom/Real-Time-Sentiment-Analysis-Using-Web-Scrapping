import time
from datetime import datetime, timezone
from typing import Dict, Any
import numpy as np
import joblib
from app.config.settings import settings
from app.preprocessing.text_cleaner import clean_text
from app.utils.logger import get_logger

logger = get_logger("sentiment_model")

class SentimentPredictor:
    """
    Real-time inference wrapper for saved sentiment analysis pipeline.
    Loads fitted TF-IDF vectorizer and trained classifier without retraining on live data.
    """
    def __init__(self, model_path: str = None):
        self.model_path = model_path or settings.MODEL_PATH
        self.pipeline_data = None
        self.model = None
        self.vectorizer = None
        self.model_name = "Default Classifier"
        self.classes = ["negative", "neutral", "positive"]
        self._load_pipeline()

    def _load_pipeline(self):
        try:
            if not self.model_path.exists():
                logger.warning(f"Artifact not found at {self.model_path}. Running training pipeline to initialize...")
                from ml.train import run_training_pipeline
                run_training_pipeline()
                
            self.pipeline_data = joblib.load(self.model_path)
            self.model = self.pipeline_data["model"]
            self.vectorizer = self.pipeline_data["vectorizer"]
            self.model_name = self.pipeline_data.get("model_name", "Classifier")
            self.classes = list(self.model.classes_) if hasattr(self.model, "classes_") else ["negative", "neutral", "positive"]
            logger.info(f"Successfully loaded model '{self.model_name}' from {self.model_path}")
        except Exception as e:
            logger.error(f"Error loading model artifact: {e}")
            self.model = None
            self.vectorizer = None

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Executes real-time inference on input text.
        """
        start_time = time.perf_counter()
        processed_at = datetime.now(timezone.utc).isoformat()

        if not text or not text.strip():
            return {
                "sentiment": "neutral",
                "score": 0.50,
                "confidence": 0.50,
                "model": self.model_name,
                "processed_at": processed_at,
                "latency_ms": 0.0
            }

        # Clean text using identical preprocessing logic
        cleaned = clean_text(text)

        if not cleaned:
            return {
                "sentiment": "neutral",
                "score": 0.50,
                "confidence": 0.50,
                "model": self.model_name,
                "processed_at": processed_at,
                "latency_ms": ((time.perf_counter() - start_time) * 1000.0)
            }

        if self.model is None or self.vectorizer is None:
            # Simple heuristic fallback if model file fails to load
            lower_text = text.lower()
            if any(w in lower_text for w in ["bad", "crash", "terrible", "worst", "bug", "hate", "issue"]):
                pred_label = "negative"
            elif any(w in lower_text for w in ["good", "great", "love", "amazing", "smooth", "excellent", "fast"]):
                pred_label = "positive"
            else:
                pred_label = "neutral"
            score = 0.75
        else:
            vec = self.vectorizer.transform([cleaned])
            pred_label = self.model.predict(vec)[0]

            # Technically defensible confidence estimation
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(vec)[0]
                class_idx = list(self.model.classes_).index(pred_label)
                score = float(probs[class_idx])
            elif hasattr(self.model, "decision_function"):
                dec = self.model.decision_function(vec)[0]
                # Softmax calibration for raw decision scores
                e_x = np.exp(dec - np.max(dec))
                probs = e_x / e_x.sum()
                score = float(np.max(probs))
            else:
                score = 0.85

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "sentiment": str(pred_label).lower(),
            "score": round(score, 4),
            "confidence": round(score, 4),
            "model": self.model_name,
            "processed_at": processed_at,
            "latency_ms": round(latency_ms, 3)
        }

# Global singleton instance
predictor = SentimentPredictor()
