import pandas as pd
from typing import Dict, Any, Tuple
from app.utils.logger import get_logger

logger = get_logger("model_selection")

def select_best_model(eval_results: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any], pd.DataFrame]:
    """
    Selects the best model prioritizing Negative-class F1-score as primary metric.
    Prints evaluation table and returns best model name, metrics, and comparison dataframe.
    """
    rows = []
    for model_name, res in eval_results.items():
        rows.append({
            "Model": model_name,
            "Accuracy": round(res["accuracy"], 4),
            "Negative Precision": round(res["negative_precision"], 4),
            "Negative Recall": round(res["negative_recall"], 4),
            "Negative F1": round(res["negative_f1"], 4),
            "Macro F1": round(res["macro_f1"], 4),
            "Latency (ms/sample)": round(res["latency_ms"], 4)
        })

    df_comparison = pd.DataFrame(rows)
    df_comparison = df_comparison.sort_values(by="Negative F1", ascending=False).reset_index(drop=True)

    logger.info("=== MODEL COMPARISON TABLE ===")
    print("\n" + df_comparison.to_string(index=False) + "\n")

    best_model_name = df_comparison.iloc[0]["Model"]
    best_metrics = eval_results[best_model_name]

    logger.info(f"Selected Production Model: '{best_model_name}' (Negative F1: {best_metrics['negative_f1']:.4f})")
    return best_model_name, best_metrics, df_comparison
