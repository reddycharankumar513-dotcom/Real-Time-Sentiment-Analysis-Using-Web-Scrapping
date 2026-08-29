import time
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

def evaluate_model(
    model, 
    X_test_vec, 
    y_test, 
    classes: list = ["negative", "neutral", "positive"]
) -> Tuple[Dict[str, Any], str]:
    """
    Evaluates a trained classifier on vectorized test data.
    Measures accuracy, per-class precision/recall/F1, classification report, confusion matrix, and latency.
    """
    start_time = time.perf_counter()
    y_pred = model.predict(X_test_vec)
    inference_latency_ms = ((time.perf_counter() - start_time) / len(y_test)) * 1000.0

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro', zero_division=0
    )

    class_metrics = {}
    for idx, cls_name in enumerate(classes):
        class_metrics[cls_name] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx])
        }

    report_str = classification_report(y_test, y_pred, target_names=classes, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "negative_f1": class_metrics.get("negative", {}).get("f1", 0.0),
        "negative_precision": class_metrics.get("negative", {}).get("precision", 0.0),
        "negative_recall": class_metrics.get("negative", {}).get("recall", 0.0),
        "class_metrics": class_metrics,
        "latency_ms": float(inference_latency_ms),
        "confusion_matrix": cm
    }

    return metrics, report_str
