from datetime import datetime, timezone
import json
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, UniqueConstraint, Index
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class SentimentPost(Base):
    """
    SQLAlchemy ORM model for storing scored sentiment posts.
    """
    __tablename__ = "sentiment_posts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    post_id = Column(String(255), nullable=False)
    source = Column(String(100), nullable=False, index=True)
    text = Column(Text, nullable=False)
    keyword = Column(String(100), nullable=False, index=True)
    sentiment = Column(String(50), nullable=False, index=True)
    confidence = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), index=True)
    processed_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    language = Column(String(10), nullable=False, default="en")
    metadata_json = Column(Text, nullable=True, default="{}")

    # Composite unique constraint to avoid duplicate post ingestion
    __table_args__ = (
        UniqueConstraint("post_id", "source", name="uq_post_source"),
        Index("idx_keyword_created", "keyword", "created_at"),
        Index("idx_sentiment_created", "sentiment", "created_at"),
    )

    def to_dict(self):
        try:
            meta = json.loads(self.metadata_json) if self.metadata_json else {}
        except Exception:
            meta = {}

        return {
            "id": self.id,
            "post_id": self.post_id,
            "source": self.source,
            "text": self.text,
            "keyword": self.keyword,
            "sentiment": self.sentiment,
            "confidence": self.confidence,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "processed_at": self.processed_at.isoformat() if self.processed_at else None,
            "language": self.language,
            "metadata": meta
        }


class SentimentAlert(Base):
    """
    SQLAlchemy ORM model for historical sentiment threshold alerts.
    """
    __tablename__ = "sentiment_alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_type = Column(String(100), nullable=False, default="NEGATIVE_SPIKE")
    keyword = Column(String(100), nullable=False, default="ALL")
    message = Column(Text, nullable=False)
    negative_percentage = Column(Float, nullable=False)
    threshold = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "alert_type": self.alert_type,
            "keyword": self.keyword,
            "message": self.message,
            "negative_percentage": round(self.negative_percentage, 2),
            "threshold": round(self.threshold, 2),
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
