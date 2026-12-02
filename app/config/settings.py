import os
from pathlib import Path
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # App General Settings
    APP_NAME: str = "Real-Time Sentiment Analysis System"
    DEMO_MODE: bool = True
    LOG_LEVEL: str = "INFO"
    
    # Base paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    ARTIFACTS_DIR: Path = BASE_DIR / "ml" / "artifacts"
    
    # Model Artifact Path
    MODEL_PATH: Path = ARTIFACTS_DIR / "sentiment_pipeline.pkl"
    JSON_MODEL_PATH: Path = ARTIFACTS_DIR / "sentiment_model.json"
    METRICS_PATH: Path = DATA_DIR / "processed" / "model_comparison.csv"
    
    # Databases & Queues
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://postgres:postgrespassword@localhost:5432/sentiment_db")
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    KAFKA_BOOTSTRAP_SERVERS: str = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    KAFKA_RAW_TOPIC: str = os.getenv("KAFKA_RAW_TOPIC", "raw_posts")
    KAFKA_SCORED_TOPIC: str = os.getenv("KAFKA_SCORED_TOPIC", "scored_posts")
    
    # Alerts
    ALERT_THRESHOLD: float = float(os.getenv("ALERT_THRESHOLD", "40.0"))
    ALERT_COOLDOWN_MINUTES: int = int(os.getenv("ALERT_COOLDOWN_MINUTES", "5"))
    SLACK_WEBHOOK_URL: str = os.getenv("SLACK_WEBHOOK_URL", "")
    
    # API Credentials (Optional)
    NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "")
    X_API_KEY: str = os.getenv("X_API_KEY", "")
    X_API_SECRET: str = os.getenv("X_API_SECRET", "")
    X_ACCESS_TOKEN: str = os.getenv("X_ACCESS_TOKEN", "")
    REDDIT_CLIENT_ID: str = os.getenv("REDDIT_CLIENT_ID", "")
    REDDIT_CLIENT_SECRET: str = os.getenv("REDDIT_CLIENT_SECRET", "")

    model_config = {
        "env_file": ".env",
        "extra": "ignore"
    }

settings = Settings()
