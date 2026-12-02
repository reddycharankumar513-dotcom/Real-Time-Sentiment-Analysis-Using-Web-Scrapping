import pytest
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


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


def test_trends_and_posts_and_model_endpoints():
    trends = client.get("/api/v1/sentiment/trends?hours=24")
    assert trends.status_code == 200
    assert isinstance(trends.json(), list)

    posts = client.get("/api/v1/posts?limit=5")
    assert posts.status_code == 200
    assert "posts" in posts.json()

    keywords = client.get("/api/v1/keywords?sentiment=negative&limit=5")
    assert keywords.status_code == 200
    assert "topics" in keywords.json()

    alerts = client.get("/api/v1/alerts?limit=5")
    assert alerts.status_code == 200
    assert "alerts" in alerts.json()

    model_info = client.get("/api/v1/model")
    assert model_info.status_code == 200
    assert "active_model" in model_info.json()


def test_collect_demo_endpoint():
    res = client.post("/api/v1/collect", json={"keyword": "cloud", "limit": 3, "source": "demo"})
    assert res.status_code == 200
    data = res.json()
    assert data["fetched_count"] == 3
    assert "stats" in data


def test_frontend_served_at_root():
    res = client.get("/")
    assert res.status_code == 200
    assert "Real-Time Sentiment Analysis System" in res.text
