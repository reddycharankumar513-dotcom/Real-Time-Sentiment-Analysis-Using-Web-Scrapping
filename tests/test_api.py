import pytest
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"

def test_stats_endpoint():
    response = client.get("/api/v1/sentiment/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_posts" in data
    assert "positive_pct" in data

def test_predict_endpoint():
    response = client.post("/api/v1/predict", json={"text": "Outstanding product design and battery life!"})
    assert response.status_code == 200
    data = response.json()
    assert "sentiment" in data
    assert "confidence" in data
    assert "latency_ms" in data
