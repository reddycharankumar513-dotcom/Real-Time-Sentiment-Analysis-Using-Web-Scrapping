import os
import time
import json
from typing import Dict, Any
from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger("redis_service")

class RedisService:
    """
    Redis counter manager for high-speed live atomic counters and rolling stats.
    Includes in-memory fallback dictionary if Redis server is unavailable.
    """
    def __init__(self):
        self.redis_client = None
        self._in_memory_store = {
            "total_count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "posts_timestamps": []
        }
        self._connect()

    def _connect(self):
        if os.getenv("VERCEL") and "localhost" in settings.REDIS_URL:
            logger.info("Skipping localhost Redis connection on Vercel; using fallback store.")
            self.redis_client = None
            return
        try:
            import redis
            client = redis.Redis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
                socket_timeout=1,
                socket_connect_timeout=1,
            )
            client.ping()
            self.redis_client = client
            logger.info(f"Connected to Redis at {settings.REDIS_URL}")
        except Exception as e:
            logger.warning(f"Redis unavailable ({e}). Using in-memory fallback store.")
            self.redis_client = None

    def record_sentiment(self, sentiment: str, keyword: str = "general") -> Dict[str, Any]:
        """
        Atomically increments counters and updates rolling metrics.
        """
        sentiment = sentiment.lower()

        if self.redis_client:
            try:
                pipe = self.redis_client.pipeline()
                pipe.incr("sentiment:total")
                pipe.incr(f"sentiment:{sentiment}")
                pipe.incr(f"keyword:{keyword}:{sentiment}")
                pipe.zadd("sentiment:timeline", {str(time.time()): time.time()})
                pipe.execute()
                
                # Clean up timestamps older than 60 seconds for posts_per_minute calculation
                one_min_ago = time.time() - 60
                self.redis_client.zremrangebyscore("sentiment:timeline", 0, one_min_ago)
            except Exception as e:
                logger.error(f"Redis pipeline error: {e}")
                self._record_in_memory(sentiment)
        else:
            self._record_in_memory(sentiment)

        return self.get_stats()

    def _record_in_memory(self, sentiment: str):
        self._in_memory_store["total_count"] += 1
        key = f"{sentiment}_count"
        if key in self._in_memory_store:
            self._in_memory_store[key] += 1
        now = time.time()
        self._in_memory_store["posts_timestamps"].append(now)
        # Keep timestamps within 60s
        self._in_memory_store["posts_timestamps"] = [
            ts for ts in self._in_memory_store["posts_timestamps"] if now - ts <= 60
        ]

    def get_stats(self) -> Dict[str, Any]:
        """
        Returns atomic current counter statistics and rolling metrics.
        """
        if self.redis_client:
            try:
                total = int(self.redis_client.get("sentiment:total") or 0)
                pos = int(self.redis_client.get("sentiment:positive") or 0)
                neg = int(self.redis_client.get("sentiment:negative") or 0)
                neu = int(self.redis_client.get("sentiment:neutral") or 0)
                ppm = self.redis_client.zcard("sentiment:timeline") or 0
                
                pos_pct = round((pos / total * 100), 2) if total > 0 else 0.0
                neg_pct = round((neg / total * 100), 2) if total > 0 else 0.0
                neu_pct = round((neu / total * 100), 2) if total > 0 else 0.0

                return {
                    "total_posts": total,
                    "positive_count": pos,
                    "negative_count": neg,
                    "neutral_count": neu,
                    "positive_pct": pos_pct,
                    "negative_pct": neg_pct,
                    "neutral_pct": neu_pct,
                    "posts_per_minute": ppm
                }
            except Exception as e:
                logger.error(f"Error fetching stats from Redis: {e}")

        # In-memory fallback response
        total = self._in_memory_store["total_count"]
        pos = self._in_memory_store["positive_count"]
        neg = self._in_memory_store["negative_count"]
        neu = self._in_memory_store["neutral_count"]
        ppm = len(self._in_memory_store["posts_timestamps"])

        pos_pct = round((pos / total * 100), 2) if total > 0 else 0.0
        neg_pct = round((neg / total * 100), 2) if total > 0 else 0.0
        neu_pct = round((neu / total * 100), 2) if total > 0 else 0.0

        return {
            "total_posts": total,
            "positive_count": pos,
            "negative_count": neg,
            "neutral_count": neu,
            "positive_pct": pos_pct,
            "negative_pct": neg_pct,
            "neutral_pct": neu_pct,
            "posts_per_minute": ppm
        }

redis_service = RedisService()
