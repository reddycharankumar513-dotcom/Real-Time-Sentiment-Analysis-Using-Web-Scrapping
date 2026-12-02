import csv
import json
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.alerts.alert_engine import alert_engine
from app.collectors.demo_collector import DemoCollector
from app.collectors.social_collectors import WebScraperCollector
from app.config.settings import settings
from app.database.connection import get_db
from app.database.models import SentimentAlert, SentimentPost
from app.models.sentiment_model import predictor
from app.services.redis_service import redis_service
from app.services.topic_analysis import extract_top_topics

router = APIRouter()

_demo_collector = DemoCollector()
_web_collector = WebScraperCollector()


# Pydantic Schemas
class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        json_schema_extra={"example": "The new product performance is amazing!"},
    )


class PredictResponse(BaseModel):
    sentiment: str
    score: float
    confidence: float
    model: str
    processed_at: str
    latency_ms: float


class CollectRequest(BaseModel):
    keyword: str = Field(default="technology", min_length=1, max_length=100)
    limit: int = Field(default=6, ge=1, le=25)
    source: str = Field(default="web", pattern="^(web|demo)$")


def _parse_created_at(value: Optional[str]) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        try:
            dt = parsedate_to_datetime(value)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return datetime.now(timezone.utc)


def _compute_db_stats(db: Session) -> dict:
    rows = db.query(SentimentPost.sentiment, func.count(SentimentPost.id)).group_by(SentimentPost.sentiment).all()
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for sent, cnt in rows:
        key = str(sent).lower()
        if key in counts:
            counts[key] += cnt

    total = sum(counts.values())
    one_min_ago = datetime.now(timezone.utc) - timedelta(minutes=1)
    ppm = db.query(func.count(SentimentPost.id)).filter(SentimentPost.processed_at >= one_min_ago).scalar() or 0

    return {
        "total_posts": total,
        "positive_count": counts["positive"],
        "negative_count": counts["negative"],
        "neutral_count": counts["neutral"],
        "positive_pct": round((counts["positive"] / total * 100), 2) if total > 0 else 0.0,
        "negative_pct": round((counts["negative"] / total * 100), 2) if total > 0 else 0.0,
        "neutral_pct": round((counts["neutral"] / total * 100), 2) if total > 0 else 0.0,
        "posts_per_minute": ppm,
    }


def _ingest_posts(posts: List[dict], db: Session) -> List[dict]:
    saved_posts = []
    for raw_post in posts:
        post_id = str(raw_post.get("post_id", ""))
        source = str(raw_post.get("source", ""))
        existing = (
            db.query(SentimentPost)
            .filter(SentimentPost.post_id == post_id, SentimentPost.source == source)
            .first()
        )
        if existing:
            continue

        prediction = predictor.predict(raw_post.get("text", ""))
        db_post = SentimentPost(
            post_id=post_id,
            source=source,
            text=raw_post.get("text", ""),
            keyword=raw_post.get("keyword", "general").lower(),
            sentiment=prediction["sentiment"].lower(),
            confidence=float(prediction["confidence"]),
            created_at=_parse_created_at(raw_post.get("created_at")),
            processed_at=datetime.now(timezone.utc),
            language=raw_post.get("language", "en"),
            metadata_json=json.dumps(raw_post.get("metadata", {})),
        )
        db.add(db_post)
        db.flush()
        saved_posts.append(db_post.to_dict())

        redis_service.record_sentiment(
            sentiment=prediction["sentiment"],
            keyword=raw_post.get("keyword", "general"),
        )

    db.commit()

    stats = redis_service.get_stats() if redis_service.redis_client else _compute_db_stats(db)
    if saved_posts:
        alert_engine.evaluate_stats(stats, keyword=saved_posts[-1].get("keyword", "ALL"))
    return saved_posts


def _ensure_demo_seeded(db: Session) -> None:
    if not settings.DEMO_MODE:
        return
    if db.query(func.count(SentimentPost.id)).scalar() > 0:
        return
    seed_keywords = ["technology", "customer_support", "product", "mobile_app", "finance"]
    seed_batch: List[dict] = []
    for kw in seed_keywords:
        seed_batch.extend(_demo_collector.fetch_posts(keyword=kw, limit=3))
    _ingest_posts(seed_batch, db)


@router.get("/health", summary="Service Health Check")
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": predictor.model is not None,
        "active_model": predictor.model_name,
        "demo_mode": settings.DEMO_MODE,
    }


@router.get("/api/v1/sentiment/stats", summary="Real-Time Sentiment Statistics")
def get_sentiment_stats(db: Session = Depends(get_db)):
    """Returns real-time atomic sentiment counters and rolling percentages from Redis or DB fallback."""
    if redis_service.redis_client:
        return redis_service.get_stats()
    _ensure_demo_seeded(db)
    return _compute_db_stats(db)


@router.get("/api/v1/sentiment/trends", summary="Historical Sentiment Trends")
def get_sentiment_trends(
    hours: int = Query(24, ge=1, le=168),
    keyword: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Returns aggregated hourly sentiment trends compatible with both PostgreSQL and SQLite."""
    _ensure_demo_seeded(db)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    query = db.query(SentimentPost.created_at, SentimentPost.sentiment).filter(
        SentimentPost.created_at >= cutoff
    )

    if keyword and keyword.lower() != "all":
        query = query.filter(SentimentPost.keyword.ilike(f"%{keyword}%"))

    rows = query.order_by(SentimentPost.created_at.asc()).all()

    trends = {}
    for created_at, sentiment in rows:
        if created_at is None:
            continue
        dt = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
        hour_bucket = dt.replace(minute=0, second=0, microsecond=0).isoformat()
        if hour_bucket not in trends:
            trends[hour_bucket] = {"timestamp": hour_bucket, "positive": 0, "negative": 0, "neutral": 0}
        sent_key = str(sentiment).lower()
        if sent_key in trends[hour_bucket]:
            trends[hour_bucket][sent_key] += 1

    return list(trends.values())


@router.get("/api/v1/posts", summary="Paginated Post Feed")
def get_posts(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    keyword: Optional[str] = None,
    sentiment: Optional[str] = None,
    source: Optional[str] = None,
    search: Optional[str] = None,
    db: Session = Depends(get_db),
):
    _ensure_demo_seeded(db)
    query = db.query(SentimentPost)
    if keyword and keyword.lower() != "all":
        query = query.filter(SentimentPost.keyword.ilike(f"%{keyword}%"))
    if sentiment and sentiment.lower() != "all":
        query = query.filter(SentimentPost.sentiment == sentiment.lower())
    if source and source.lower() != "all":
        query = query.filter(SentimentPost.source.ilike(f"%{source}%"))
    if search and search.strip():
        query = query.filter(SentimentPost.text.ilike(f"%{search.strip()}%"))

    total = query.count()
    posts = query.order_by(SentimentPost.created_at.desc()).offset((page - 1) * limit).limit(limit).all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "posts": [p.to_dict() for p in posts],
    }


@router.post("/api/v1/predict", response_model=PredictResponse, summary="Real-Time Text Classification")
def predict_sentiment(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    return predictor.predict(req.text)


@router.post("/api/v1/collect", summary="Collect & Score Live Web or Demo Posts")
def collect_and_score(req: CollectRequest, db: Session = Depends(get_db)):
    collector = _web_collector if req.source == "web" else _demo_collector
    raw_posts = collector.fetch_posts(keyword=req.keyword.strip(), limit=req.limit)
    saved_posts = _ingest_posts(raw_posts, db)
    stats = redis_service.get_stats() if redis_service.redis_client else _compute_db_stats(db)
    return {
        "keyword": req.keyword.strip(),
        "requested_source": req.source,
        "fetched_count": len(raw_posts),
        "saved_count": len(saved_posts),
        "stats": stats,
        "posts": saved_posts,
    }


@router.get("/api/v1/keywords", summary="Top Extracted Topics & Keywords")
def get_top_keywords(
    sentiment: str = Query("negative"),
    limit: int = Query(10, ge=1, le=50),
    keyword: Optional[str] = None,
    db: Session = Depends(get_db),
):
    _ensure_demo_seeded(db)
    query = db.query(SentimentPost.text).filter(SentimentPost.sentiment == sentiment.lower())
    if keyword and keyword.lower() != "all":
        query = query.filter(SentimentPost.keyword.ilike(f"%{keyword}%"))
    posts = query.order_by(SentimentPost.created_at.desc()).limit(100).all()

    texts = [p.text for p in posts]
    topics = extract_top_topics(texts, top_n=limit)
    return {"sentiment": sentiment, "topics": topics}


@router.get("/api/v1/alerts", summary="Recent Triggered Threshold Alerts")
def get_alerts(limit: int = Query(20, ge=1, le=50), db: Session = Depends(get_db)):
    alerts = db.query(SentimentAlert).order_by(SentimentAlert.created_at.desc()).limit(limit).all()
    return {
        "current_threshold": settings.ALERT_THRESHOLD,
        "alerts": [a.to_dict() for a in alerts],
    }


@router.get("/api/v1/model", summary="Active ML Model Information")
def get_model_info():
    metrics = predictor.pipeline_data.get("metrics", {}) if predictor.pipeline_data else {}
    candidate_models = []
    if settings.METRICS_PATH.exists():
        with settings.METRICS_PATH.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                candidate_models.append(row)

    return {
        "active_model": predictor.model_name,
        "artifacts_path": str(settings.MODEL_PATH),
        "vectorizer": "TF-IDF (max_features=5000, ngram_range=(1,2))",
        "metrics": metrics,
        "candidate_models": candidate_models,
    }
