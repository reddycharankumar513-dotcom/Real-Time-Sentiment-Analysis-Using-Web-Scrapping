import pytest
from app.models.sentiment_model import SentimentPredictor


def test_sentiment_predictor_inference():
    predictor = SentimentPredictor()

    pos_res = predictor.predict("This product is amazing, fast, and excellent!")
    assert pos_res["sentiment"] in ["positive", "neutral"]
    assert "score" in pos_res
    assert "confidence" in pos_res
    assert "latency_ms" in pos_res

    neg_res = predictor.predict("The application keeps crashing and customer support is terrible.")
    assert neg_res["sentiment"] in ["negative", "neutral"]
    assert neg_res["score"] > 0.0


def test_portable_json_model_parity():
    sklearn_pred = SentimentPredictor()
    portable_pred = SentimentPredictor()
    portable_pred.vectorizer = None
    assert portable_pred._load_portable() is True

    for text in [
        "Outstanding performance and super fast UI!",
        "Application keeps crashing, terrible customer support.",
        "The company published a quarterly update today.",
    ]:
        r1 = sklearn_pred.predict(text)
        r2 = portable_pred.predict(text)
        assert r1["sentiment"] == r2["sentiment"]
        assert abs(r1["confidence"] - r2["confidence"]) < 1e-3


def test_empty_predict():
    predictor = SentimentPredictor()
    res = predictor.predict("")
    assert res["sentiment"] == "neutral"
    assert res["score"] == 0.50
