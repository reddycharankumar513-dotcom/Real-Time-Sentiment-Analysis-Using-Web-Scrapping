import time
import json
import requests
from datetime import datetime, timezone
from app.config.settings import settings
from app.database.connection import SessionLocal
from app.database.models import SentimentAlert
from app.utils.logger import get_logger

logger = get_logger("alert_engine")

class AlertEngine:
    """
    Evaluates real-time negative sentiment spikes against user threshold.
    Dispatches alerts to Console, Slack Webhook, and Database logs with configurable cooldown.
    """
    def __init__(self):
        self.threshold = settings.ALERT_THRESHOLD
        self.cooldown_seconds = settings.ALERT_COOLDOWN_MINUTES * 60
        self.last_alert_time = 0
        self.recent_alerts = []

    def evaluate_stats(self, stats: dict, keyword: str = "ALL"):
        total = stats.get("total_posts", 0)
        neg_pct = stats.get("negative_pct", 0.0)

        # Minimum post count required before evaluating alerts
        if total < 5:
            return

        now = time.time()
        if neg_pct >= self.threshold:
            if (now - self.last_alert_time) >= self.cooldown_seconds:
                msg = f"⚠️ ALERT: Negative sentiment spike detected for '{keyword}'! Current Negative Rate: {neg_pct}% (Threshold: {self.threshold}%)"
                self._trigger_alert(msg, neg_pct, keyword)
                self.last_alert_time = now

    def _trigger_alert(self, message: str, neg_pct: float, keyword: str):
        logger.warning(f"*** ALERT TRIGGERED ***: {message}")

        alert_record = {
            "alert_type": "NEGATIVE_SENTIMENT_SPIKE",
            "keyword": keyword,
            "message": message,
            "negative_percentage": neg_pct,
            "threshold": self.threshold,
            "created_at": datetime.now(timezone.utc).isoformat()
        }
        self.recent_alerts.insert(0, alert_record)
        if len(self.recent_alerts) > 50:
            self.recent_alerts.pop()

        # 1. Save to Database
        try:
            db = SessionLocal()
            db_alert = SentimentAlert(
                alert_type="NEGATIVE_SENTIMENT_SPIKE",
                keyword=keyword,
                message=message,
                negative_percentage=neg_pct,
                threshold=self.threshold
            )
            db.add(db_alert)
            db.commit()
            db.close()
        except Exception as e:
            logger.error(f"Failed saving alert to DB: {e}")

        # 2. Dispatch Slack Webhook if configured
        if settings.SLACK_WEBHOOK_URL:
            try:
                requests.post(
                    settings.SLACK_WEBHOOK_URL,
                    json={"text": message},
                    timeout=3
                )
                logger.info("Alert notification dispatched to Slack webhook.")
            except Exception as e:
                logger.error(f"Failed sending Slack alert webhook: {e}")

alert_engine = AlertEngine()
