from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta, timezone

from app.database.connection import get_db
from app.database.models import SentimentPost, SentimentAlert
from app.models.sentiment_model import predictor
from app.services.redis_service import redis_service
from app.services.topic_analysis import extract_top_topics
from app.alerts.alert_engine import alert_engine
from app.config.settings import settings

router = APIRouter()

# Pydantic Schemas
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, json_schema_extra={"example": "The new product performance is amazing!"})

class PredictResponse(BaseModel):
    sentiment: str
    score: float
    confidence: float
    model: str
    processed_at: str
    latency_ms: float

@router.get("/health", summary="Service Health Check")
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": predictor.model is not None,
        "demo_mode": settings.DEMO_MODE
    }

@router.get("/api/v1/sentiment/stats", summary="Real-Time Sentiment Statistics")
def get_sentiment_stats():
    """
    Returns real-time atomic sentiment counters and rolling percentages from Redis/Cache.
    """
    return redis_service.get_stats()

@router.get("/api/v1/sentiment/trends", summary="Historical Sentiment Trends")
def get_sentiment_trends(
    hours: int = Query(24, ge=1, le=168),
    keyword: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Returns aggregated hourly sentiment trends from PostgreSQL.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    query = db.query(
        func.date_trunc('hour', SentimentPost.created_at).label('hour'),
        SentimentPost.sentiment,
        func.count(SentimentPost.id).label('count')
    ).filter(SentimentPost.created_at >= cutoff)

    if keyword and keyword.lower() != "all":
        query = query.filter(SentimentPost.keyword == keyword.lower())

    results = query.group_by('hour', SentimentPost.sentiment).order_by('hour').all()

    trends = {}
    for row in results:
        hour_str = row.hour.isoformat() if hasattr(row.hour, 'isoformat') else str(row.hour)
        if hour_str not in trends:
            trends[hour_str] = {"timestamp": hour_str, "positive": 0, "negative": 0, "neutral": 0}
        trends[hour_str][row.sentiment.lower()] = row.count

    return list(trends.values())

@router.get("/api/v1/posts", summary="Paginated Post Feed")
def get_posts(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    keyword: Optional[str] = None,
    sentiment: Optional[str] = None,
    source: Optional[str] = None,
    db: Session = Depends(get_db)
):
    query = db.query(SentimentPost)
    if keyword and keyword.lower() != "all":
        query = query.filter(SentimentPost.keyword == keyword.lower())
    if sentiment and sentiment.lower() != "all":
        query = query.filter(SentimentPost.sentiment == sentiment.lower())
    if source and source.lower() != "all":
        query = query.filter(SentimentPost.source.ilike(f"%{source}%"))

    total = query.count()
    posts = query.order_by(SentimentPost.created_at.desc()).offset((page - 1) * limit).limit(limit).all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "posts": [p.to_dict() for p in posts]
    }

@router.post("/api/v1/predict", response_model=PredictResponse, summary="Real-Time Text Classification")
def predict_sentiment(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    res = predictor.predict(req.text)
    return res

@router.get("/api/v1/keywords", summary="Top Extracted Topics & Keywords")
def get_top_keywords(
    sentiment: str = Query("negative"),
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    posts = db.query(SentimentPost.text).filter(
        SentimentPost.sentiment == sentiment.lower()
    ).order_by(SentimentPost.created_at.desc()).limit(100).all()

    texts = [p.text for p in posts]
    topics = extract_top_topics(texts, top_n=limit)
    return {"sentiment": sentiment, "topics": topics}

@router.get("/api/v1/alerts", summary="Recent Triggered Threshold Alerts")
def get_alerts(limit: int = Query(20, ge=1, le=50), db: Session = Depends(get_db)):
    alerts = db.query(SentimentAlert).order_by(SentimentAlert.created_at.desc()).limit(limit).all()
    return {
        "current_threshold": settings.ALERT_THRESHOLD,
        "alerts": [a.to_dict() for a in alerts]
    }

@router.get("/api/v1/model", summary="Active ML Model Information")
def get_model_info():
    metrics = predictor.pipeline_data.get("metrics", {}) if predictor.pipeline_data else {}
    return {
        "active_model": predictor.model_name,
        "artifacts_path": str(settings.MODEL_PATH),
        "vectorizer": "TF-IDF (max_features=5000, ngram_range=(1,2))",
        "metrics": metrics
    }
