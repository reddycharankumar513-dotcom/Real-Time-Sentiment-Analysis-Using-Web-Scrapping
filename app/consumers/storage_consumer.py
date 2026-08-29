import json
import time
from datetime import datetime, timezone
from typing import Dict, Any
from app.config.settings import settings
from app.database.connection import SessionLocal
from app.database.models import SentimentPost
from app.services.redis_service import redis_service
from app.alerts.alert_engine import alert_engine
from app.producers.kafka_producer import scored_posts_queue
from app.utils.logger import get_logger

logger = get_logger("storage_consumer")

class StorageConsumer:
    """
    Consumer responsible for persisting scored posts into database,
    updating Redis counters, and evaluating alert thresholds.
    """
    def __init__(self):
        self.kafka_consumer = None
        self.running = False
        self._init_consumer()

    def _init_consumer(self):
        try:
            from kafka import KafkaConsumer
            self.kafka_consumer = KafkaConsumer(
                settings.KAFKA_SCORED_TOPIC,
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
                group_id="storage_persister_group",
                auto_offset_reset="latest",
                value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                consumer_timeout_ms=1000
            )
            logger.info("Kafka storage consumer initialized successfully.")
        except Exception as e:
            logger.warning(f"Kafka consumer connection failed ({e}). Operating in memory fallback mode.")
            self.kafka_consumer = None

    def process_scored_post(self, scored_post: Dict[str, Any]):
        db = SessionLocal()
        try:
            # Prevent duplicates using post_id + source check
            post_id = str(scored_post.get("post_id", ""))
            source = str(scored_post.get("source", ""))
            
            existing = db.query(SentimentPost).filter(
                SentimentPost.post_id == post_id,
                SentimentPost.source == source
            ).first()

            if not existing:
                created_at_str = scored_post.get("created_at")
                try:
                    created_at_dt = datetime.fromisoformat(created_at_str.replace("Z", "+00:00")) if created_at_str else datetime.now(timezone.utc)
                except Exception:
                    created_at_dt = datetime.now(timezone.utc)

                db_post = SentimentPost(
                    post_id=post_id,
                    source=source,
                    text=scored_post.get("text", ""),
                    keyword=scored_post.get("keyword", "general").lower(),
                    sentiment=scored_post.get("sentiment", "neutral").lower(),
                    confidence=float(scored_post.get("confidence", 0.0)),
                    created_at=created_at_dt,
                    processed_at=datetime.now(timezone.utc),
                    language=scored_post.get("language", "en"),
                    metadata_json=json.dumps(scored_post.get("metadata", {}))
                )
                db.add(db_post)
                db.commit()

            # Update Redis counters & evaluate alert threshold
            stats = redis_service.record_sentiment(
                sentiment=scored_post.get("sentiment", "neutral"),
                keyword=scored_post.get("keyword", "general")
            )

            alert_engine.evaluate_stats(stats, keyword=scored_post.get("keyword", "general"))

        except Exception as e:
            db.rollback()
            logger.error(f"Error persisting post to DB: {e}")
        finally:
            db.close()

    def start_polling(self, max_iterations: int = None):
        self.running = True
        iterations = 0

        while self.running:
            if max_iterations and iterations >= max_iterations:
                break

            processed_count = 0

            # 1. Kafka polling
            if self.kafka_consumer:
                try:
                    records = self.kafka_consumer.poll(timeout_ms=1000)
                    for topic_partition, messages in records.items():
                        for msg in messages:
                            self.process_scored_post(msg.value)
                            processed_count += 1
                except Exception as e:
                    logger.error(f"Kafka storage consumer polling error: {e}")

            # 2. In-memory queue polling
            while not scored_posts_queue.empty():
                try:
                    scored_post = scored_posts_queue.get_nowait()
                    self.process_scored_post(scored_post)
                    processed_count += 1
                except Exception:
                    break

            if processed_count == 0:
                time.sleep(0.5)

            iterations += 1

    def stop(self):
        self.running = False
