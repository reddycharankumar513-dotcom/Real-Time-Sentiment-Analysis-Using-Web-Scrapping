import json
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from app.config.settings import settings
from app.preprocessing.text_cleaner import clean_text
from app.utils.logger import get_logger

logger = get_logger("sentiment_model")

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


class PortablePipeline:
    """
    Pure-Python TF-IDF + linear/calibrated classifier inference engine loaded from JSON.
    Produces identical predictions to scikit-learn without requiring numpy/scipy/sklearn in serverless builds.
    """

    def __init__(self, payload: Dict[str, Any]):
        self.model_name = payload.get("model_name", "Linear SVM")
        self.classes: List[str] = payload.get("classes", ["negative", "neutral", "positive"])
        self.metrics: Dict[str, Any] = payload.get("metrics", {})

        vec_cfg = payload["vectorizer"]
        self.vocabulary: Dict[str, int] = vec_cfg["vocabulary"]
        self.idf: List[float] = vec_cfg["idf"]
        self.ngram_range = tuple(vec_cfg.get("ngram_range", [1, 2]))
        self.classifier = payload["classifier"]

    def _vectorize(self, cleaned_text: str) -> Dict[int, float]:
        tokens = _TOKEN_RE.findall(cleaned_text.lower())
        ngrams: List[str] = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            if n == 1:
                ngrams.extend(tokens)
            elif len(tokens) >= n:
                ngrams.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

        tf_counts = Counter(ngrams)
        weights: Dict[int, float] = {}
        norm_sq = 0.0
        for term, count in tf_counts.items():
            idx = self.vocabulary.get(term)
            if idx is not None:
                val = count * self.idf[idx]
                weights[idx] = val
                norm_sq += val * val

        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for idx in weights:
                weights[idx] *= inv_norm
        return weights

    @staticmethod
    def _dot(sparse_vec: Dict[int, float], dense_row: List[float]) -> float:
        return sum(val * dense_row[idx] for idx, val in sparse_vec.items())

    @staticmethod
    def _softmax(logits: List[float]) -> List[float]:
        max_v = max(logits)
        exps = [math.exp(v - max_v) for v in logits]
        total = sum(exps) or 1.0
        return [e / total for e in exps]

    def predict_probs(self, cleaned_text: str) -> tuple[str, float]:
        vec = self._vectorize(cleaned_text)
        clf_type = self.classifier.get("type")

        if clf_type == "CalibratedLinear":
            estimators = self.classifier["estimators"]
            avg_probs = [0.0] * len(self.classes)
            for est in estimators:
                scores = [
                    self._dot(vec, est["coef"][k]) + est["intercept"][k]
                    for k in range(len(self.classes))
                ]
                cal_probs = []
                for k, cal in enumerate(est["calibrators"]):
                    z = cal["a"] * scores[k] + cal["b"]
                    # Numerically stable sigmoid 1 / (1 + exp(z))
                    p = 1.0 / (1.0 + math.exp(z)) if z < 50 else 0.0
                    cal_probs.append(p)
                total = sum(cal_probs)
                if total > 0:
                    cal_probs = [p / total for p in cal_probs]
                else:
                    cal_probs = [1.0 / len(self.classes)] * len(self.classes)
                for k in range(len(self.classes)):
                    avg_probs[k] += cal_probs[k] / len(estimators)
            best_idx = max(range(len(avg_probs)), key=lambda i: avg_probs[i])
            return self.classes[best_idx], float(avg_probs[best_idx])

        if clf_type == "Linear":
            coef = self.classifier["coef"]
            intercept = self.classifier["intercept"]
            logits = [self._dot(vec, coef[k]) + intercept[k] for k in range(len(self.classes))]
            probs = self._softmax(logits)
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            return self.classes[best_idx], float(probs[best_idx])

        if clf_type == "MultinomialNB":
            flp = self.classifier["feature_log_prob"]
            clp = self.classifier["class_log_prior"]
            log_probs = [self._dot(vec, flp[k]) + clp[k] for k in range(len(self.classes))]
            probs = self._softmax(log_probs)
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            return self.classes[best_idx], float(probs[best_idx])

        return "neutral", 0.50


class SentimentPredictor:
    """
    Real-time inference wrapper for saved sentiment analysis pipeline.
    Uses scikit-learn pickle locally when available, and seamlessly uses portable JSON weights in serverless builds.
    """

    def __init__(self, model_path: Path = None, json_model_path: Path = None):
        self.model_path = Path(model_path) if model_path else settings.MODEL_PATH
        self.json_model_path = Path(json_model_path) if json_model_path else settings.JSON_MODEL_PATH
        self.pipeline_data = None
        self.model = None
        self.vectorizer = None
        self.portable_model: PortablePipeline | None = None
        self.model_name = "Default Classifier"
        self.classes = ["negative", "neutral", "positive"]
        self._load_pipeline()

    def _load_portable(self) -> bool:
        if not self.json_model_path.exists():
            return False
        payload = json.loads(self.json_model_path.read_text(encoding="utf-8"))
        self.portable_model = PortablePipeline(payload)
        self.model_name = self.portable_model.model_name
        self.classes = self.portable_model.classes
        self.pipeline_data = {
            "model_name": self.model_name,
            "metrics": self.portable_model.metrics,
            "classes": self.classes,
        }
        # Set sentinel so health check reports model_loaded = True
        self.model = self.portable_model
        logger.info(f"Loaded portable JSON model '{self.model_name}' from {self.json_model_path}")
        return True

    def _load_pipeline(self):
        # Prefer scikit-learn pickle when joblib/sklearn are available locally
        try:
            import joblib  # noqa: F401
            import sklearn  # noqa: F401

            if not self.model_path.exists() and not self.json_model_path.exists():
                logger.warning(f"Artifact not found at {self.model_path}. Running training pipeline to initialize...")
                from ml.train import run_training_pipeline
                run_training_pipeline()

            if self.model_path.exists():
                self.pipeline_data = joblib.load(self.model_path)
                self.model = self.pipeline_data["model"]
                self.vectorizer = self.pipeline_data["vectorizer"]
                self.model_name = self.pipeline_data.get("model_name", "Classifier")
                self.classes = (
                    list(self.model.classes_)
                    if hasattr(self.model, "classes_")
                    else ["negative", "neutral", "positive"]
                )
                logger.info(f"Successfully loaded model '{self.model_name}' from {self.model_path}")
                return
        except ImportError:
            logger.info("scikit-learn/joblib not installed; using portable JSON inference engine.")
        except Exception as e:
            logger.warning(f"Could not load pickle model ({e}); attempting portable JSON fallback.")

        try:
            if self._load_portable():
                return
        except Exception as e:
            logger.error(f"Error loading portable JSON model: {e}")

        self.model = None
        self.vectorizer = None
        self.portable_model = None

    def predict(self, text: str) -> Dict[str, Any]:
        """Executes real-time inference on input text."""
        start_time = time.perf_counter()
        processed_at = datetime.now(timezone.utc).isoformat()

        if not text or not text.strip():
            return {
                "sentiment": "neutral",
                "score": 0.50,
                "confidence": 0.50,
                "model": self.model_name,
                "processed_at": processed_at,
                "latency_ms": 0.0,
            }

        cleaned = clean_text(text)

        if not cleaned:
            return {
                "sentiment": "neutral",
                "score": 0.50,
                "confidence": 0.50,
                "model": self.model_name,
                "processed_at": processed_at,
                "latency_ms": round((time.perf_counter() - start_time) * 1000.0, 3),
            }

        if self.portable_model is not None and self.vectorizer is None:
            pred_label, score = self.portable_model.predict_probs(cleaned)
        elif self.model is not None and self.vectorizer is not None:
            vec = self.vectorizer.transform([cleaned])
            pred_label = self.model.predict(vec)[0]

            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(vec)[0]
                class_idx = list(self.model.classes_).index(pred_label)
                score = float(probs[class_idx])
            elif hasattr(self.model, "decision_function"):
                import numpy as np
                dec = self.model.decision_function(vec)[0]
                e_x = np.exp(dec - np.max(dec))
                probs = e_x / e_x.sum()
                score = float(np.max(probs))
            else:
                score = 0.85
        else:
            lower_text = text.lower()
            if any(w in lower_text for w in ["bad", "crash", "terrible", "worst", "bug", "hate", "issue"]):
                pred_label = "negative"
            elif any(w in lower_text for w in ["good", "great", "love", "amazing", "smooth", "excellent", "fast"]):
                pred_label = "positive"
            else:
                pred_label = "neutral"
            score = 0.75

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "sentiment": str(pred_label).lower(),
            "score": round(score, 4),
            "confidence": round(score, 4),
            "model": self.model_name,
            "processed_at": processed_at,
            "latency_ms": round(latency_ms, 3),
        }


# Global singleton instance
predictor = SentimentPredictor()
