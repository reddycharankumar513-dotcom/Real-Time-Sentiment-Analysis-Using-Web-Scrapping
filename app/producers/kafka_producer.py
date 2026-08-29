import json
import queue
from typing import Dict, Any
from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger("kafka_producer")

# In-memory fallback queue for DEMO mode without external Kafka cluster
raw_posts_queue = queue.Queue()
scored_posts_queue = queue.Queue()

class StreamProducer:
    """
    Kafka Producer wrapper that publishes raw & scored posts to Kafka topics.
    Automatically falls back to in-memory queues when Kafka is offline.
    """
    def __init__(self):
        self.producer = None
        self._connect()

    def _connect(self):
        try:
            from kafka import KafkaProducer
            self.producer = KafkaProducer(
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                request_timeout_ms=3000
            )
            logger.info(f"Connected to Kafka Producer at {settings.KAFKA_BOOTSTRAP_SERVERS}")
        except Exception as e:
            logger.warning(f"Kafka unavailable ({e}). Using in-memory fallback queue.")
            self.producer = None

    def publish_raw_post(self, post_data: Dict[str, Any]):
        """Publishes collected raw post to raw_posts topic."""
        topic = settings.KAFKA_RAW_TOPIC
        if self.producer:
            try:
                self.producer.send(topic, post_data)
                self.producer.flush()
            except Exception as e:
                logger.error(f"Failed sending to Kafka raw_posts: {e}")
                raw_posts_queue.put(post_data)
        else:
            raw_posts_queue.put(post_data)

    def publish_scored_post(self, scored_data: Dict[str, Any]):
        """Publishes model-scored post to scored_posts topic."""
        topic = settings.KAFKA_SCORED_TOPIC
        if self.producer:
            try:
                self.producer.send(topic, scored_data)
                self.producer.flush()
            except Exception as e:
                logger.error(f"Failed sending to Kafka scored_posts: {e}")
                scored_posts_queue.put(scored_data)
        else:
            scored_posts_queue.put(scored_data)

stream_producer = StreamProducer()
