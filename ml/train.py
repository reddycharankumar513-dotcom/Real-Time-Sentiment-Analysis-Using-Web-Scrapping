import json
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from app.preprocessing.text_cleaner import clean_text
from app.config.settings import settings
from app.utils.logger import get_logger
from ml.evaluate import evaluate_model
from ml.model_selection import select_best_model

logger = get_logger("train")


def _export_portable_model(
    best_model,
    vectorizer,
    best_name: str,
    best_metrics: dict,
    classes: list,
    output_path: Path,
) -> None:
    """Exports a JSON representation of the TF-IDF vectorizer and classifier for lightweight serverless inference."""
    vocab = {term: int(idx) for term, idx in vectorizer.vocabulary_.items()}
    idf = [float(x) for x in vectorizer.idf_.tolist()]

    classifier_payload = {"type": type(best_model).__name__}

    if hasattr(best_model, "calibrated_classifiers_"):
        estimators = []
        for cc in best_model.calibrated_classifiers_:
            est = cc.estimator
            calibrators = [{"a": float(c.a_), "b": float(c.b_)} for c in cc.calibrators]
            estimators.append({
                "coef": est.coef_.tolist(),
                "intercept": est.intercept_.tolist(),
                "calibrators": calibrators,
            })
        classifier_payload["type"] = "CalibratedLinear"
        classifier_payload["estimators"] = estimators
    elif hasattr(best_model, "coef_") and hasattr(best_model, "intercept_"):
        classifier_payload["type"] = "Linear"
        classifier_payload["coef"] = best_model.coef_.tolist()
        classifier_payload["intercept"] = best_model.intercept_.tolist()
    elif hasattr(best_model, "feature_log_prob_") and hasattr(best_model, "class_log_prior_"):
        classifier_payload["type"] = "MultinomialNB"
        classifier_payload["feature_log_prob"] = best_model.feature_log_prob_.tolist()
        classifier_payload["class_log_prior"] = best_model.class_log_prior_.tolist()

    payload = {
        "model_name": best_name,
        "classes": [str(c) for c in (best_model.classes_.tolist() if hasattr(best_model, "classes_") else classes)],
        "metrics": best_metrics,
        "vectorizer": {
            "vocabulary": vocab,
            "idf": idf,
            "ngram_range": list(vectorizer.ngram_range),
        },
        "classifier": classifier_payload,
    }
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    logger.info(f"Exported portable JSON model artifact to: {output_path}")


def run_training_pipeline(dataset_path: str = None) -> str:
    if dataset_path is None:
        dataset_path = settings.DATA_DIR / "raw" / "sample_dataset.csv"
        
    logger.info(f"Loading labeled dataset from: {dataset_path}")
    df = pd.read_csv(dataset_path)
    
    if "text" not in df.columns or "sentiment" not in df.columns:
        raise ValueError("Dataset must contain 'text' and 'sentiment' columns.")

    # 1. Apply standardized cleaning (Lowercase, Remove Mentions, Stopwords, Lemmatize)
    logger.info("Applying NLP preprocessing clean_text to dataset...")
    df["cleaned_text"] = df["text"].apply(clean_text)
    
    # Filter empty cleaned texts
    df = df[df["cleaned_text"].str.strip() != ""].reset_index(drop=True)

    X = df["cleaned_text"]
    y = df["sentiment"].str.lower()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 2. TF-IDF Vectorization: unigrams + bigrams (max_features=5000)
    logger.info("Fitting TF-IDF vectorizer (max_features=5000, ngram_range=(1,2))...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 3. Candidate Model Instances matching Infographic specifications:
    # 1) Naive Bayes
    # 2) Linear SVM
    # 3) Logistic Regression
    # 4) SVM (Kernelized RBF SVC)
    models = {
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(random_state=42, dual="auto"), cv=3),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42)
    }

    eval_results = {}
    trained_models = {}

    classes = ["negative", "neutral", "positive"]

    for name, model in models.items():
        logger.info(f"Training model: '{name}'...")
        model.fit(X_train_vec, y_train)
        metrics, report_str = evaluate_model(model, X_test_vec, y_test, classes=classes)
        eval_results[name] = metrics
        trained_models[name] = model
        logger.info(f"Finished evaluating '{name}' | Negative F1: {metrics['negative_f1']:.4f}")

    # 4. Model Selection based on Negative-class F1
    best_name, best_metrics, df_comparison = select_best_model(eval_results)
    best_model = trained_models[best_name]

    # Save artifacts
    settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (settings.DATA_DIR / "processed").mkdir(parents=True, exist_ok=True)

    artifact_data = {
        "model": best_model,
        "vectorizer": vectorizer,
        "model_name": best_name,
        "metrics": best_metrics,
        "all_eval_results": eval_results,
        "classes": classes
    }

    joblib.dump(artifact_data, settings.MODEL_PATH)
    logger.info(f"Persisted pipeline artifact to: {settings.MODEL_PATH}")

    _export_portable_model(
        best_model=best_model,
        vectorizer=vectorizer,
        best_name=best_name,
        best_metrics=best_metrics,
        classes=classes,
        output_path=settings.JSON_MODEL_PATH,
    )

    df_comparison.to_csv(settings.METRICS_PATH, index=False)
    logger.info(f"Saved model comparison table to: {settings.METRICS_PATH}")

    return str(settings.MODEL_PATH)

if __name__ == "__main__":
    run_training_pipeline()
