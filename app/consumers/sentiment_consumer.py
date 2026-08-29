import json
import time
from typing import Dict, Any
from app.config.settings import settings
from app.models.sentiment_model import predictor
from app.producers.kafka_producer import stream_producer, raw_posts_queue
from app.utils.logger import get_logger

logger = get_logger("sentiment_consumer")

class SentimentConsumer:
    """
    Kafka Consumer service for raw_posts.
    Consumes raw text messages, performs NLP & ML inference, and forwards scored records.
    """
    def __init__(self):
        self.kafka_consumer = None
        self.running = False
        self._init_consumer()

    def _init_consumer(self):
        try:
            from kafka import KafkaConsumer
            self.kafka_consumer = KafkaConsumer(
                settings.KAFKA_RAW_TOPIC,
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
                group_id="sentiment_scoring_group",
                auto_offset_reset="latest",
                value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                consumer_timeout_ms=1000
            )
            logger.info("Kafka sentiment consumer initialized successfully.")
        except Exception as e:
            logger.warning(f"Kafka consumer connection failed ({e}). Operating in memory fallback mode.")
            self.kafka_consumer = None

    def process_message(self, raw_post: Dict[str, Any]) -> Dict[str, Any]:
        text = raw_post.get("text", "")
        prediction = predictor.predict(text)
        
        scored_post = {
            **raw_post,
            "sentiment": prediction["sentiment"],
            "confidence": prediction["confidence"],
            "model_name": prediction["model"],
            "processed_at": prediction["processed_at"],
            "inference_latency_ms": prediction["latency_ms"]
        }
        return scored_post

    def start_polling(self, max_iterations: int = None):
        self.running = True
        iterations = 0

        while self.running:
            if max_iterations and iterations >= max_iterations:
                break

            processed_count = 0

            # 1. Poll real Kafka topic if available
            if self.kafka_consumer:
                try:
                    records = self.kafka_consumer.poll(timeout_ms=1000)
                    for topic_partition, messages in records.items():
                        for msg in messages:
                            scored = self.process_message(msg.value)
                            stream_producer.publish_scored_post(scored)
                            processed_count += 1
                except Exception as e:
                    logger.error(f"Kafka consumer polling error: {e}")

            # 2. Process in-memory queue fallback
            while not raw_posts_queue.empty():
                try:
                    raw_post = raw_posts_queue.get_nowait()
                    scored = self.process_message(raw_post)
                    stream_producer.publish_scored_post(scored)
                    processed_count += 1
                except Exception:
                    break

            if processed_count == 0:
                time.sleep(0.5)

            iterations += 1

    def stop(self):
        self.running = False
