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

def test_empty_predict():
    predictor = SentimentPredictor()
    res = predictor.predict("")
    assert res["sentiment"] == "neutral"
    assert res["score"] == 0.50
