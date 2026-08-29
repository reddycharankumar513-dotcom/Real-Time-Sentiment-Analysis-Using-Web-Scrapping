import sys
import time
import threading
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import settings
from app.utils.logger import get_logger
from app.collectors.demo_collector import DemoCollector
from app.producers.kafka_producer import stream_producer
from app.consumers.sentiment_consumer import SentimentConsumer
from app.consumers.storage_consumer import StorageConsumer
from ml.train import run_training_pipeline

logger = get_logger("run_demo")

def run_demo_stream():
    logger.info("==================================================================")
    logger.info("🚀 STARTING REAL-TIME SENTIMENT ANALYSIS PIPELINE (DEMO MODE)")
    logger.info("==================================================================")

    # 1. Ensure Model Artifact Exists
    if not settings.MODEL_PATH.exists():
        logger.info("Model artifact not found. Initializing training pipeline...")
        run_training_pipeline()

    # 2. Instantiate Consumers
    sentiment_consumer = SentimentConsumer()
    storage_consumer = StorageConsumer()

    # 3. Start Consumer Background Threads
    t_sentiment = threading.Thread(target=sentiment_consumer.start_polling, daemon=True)
    t_storage = threading.Thread(target=storage_consumer.start_polling, daemon=True)

    t_sentiment.start()
    t_storage.start()

    logger.info("✅ Pipeline consumers started cleanly in background threads.")

    # 4. Ingest Demo Posts Loop
    collector = DemoCollector()
    keywords = ["technology", "customer_support", "product", "mobile_app", "finance"]

    logger.info("📡 Continuously generating and streaming realistic DEMO posts into Kafka pipeline...")
    logger.info("💡 To view the Live Dashboard:  streamlit run dashboard/streamlit_app.py")
    logger.info("💡 To access FastAPI Swagger:   uvicorn app.api.main:app --port 8000")
    logger.info("Press Ctrl+C to stop.\n")

    try:
        count = 0
        while True:
            for kw in keywords:
                posts = collector.fetch_posts(keyword=kw, limit=2)
                for p in posts:
                    stream_producer.publish_raw_post(p)
                    count += 1
                    time.sleep(0.3)

            logger.info(f"Ingested and scored {count} streaming posts total...")
            time.sleep(2)
    except KeyboardInterrupt:
        logger.info("Stopping demo stream pipeline...")
        sentiment_consumer.stop()
        storage_consumer.stop()
        logger.info("Demo pipeline stopped successfully.")

if __name__ == "__main__":
    run_demo_stream()
