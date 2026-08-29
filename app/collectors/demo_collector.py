import random
import uuid
from datetime import datetime, timezone
from typing import List, Dict, Any
from app.collectors.base_collector import BaseCollector
from app.utils.logger import get_logger

logger = get_logger("demo_collector")

class DemoCollector(BaseCollector):
    """
    Synthetic realistic social media & news data generator for DEMO mode.
    Generates realistic user reviews, tweets, and news items for any requested keyword.
    """
    def __init__(self):
        super().__init__(name="demo_generator")
        
        self.positive_templates = [
            "The new {keyword} release is incredible! Super fast performance and sleek UI.",
            "Really loving the updated {keyword} features. Customer service was super helpful too!",
            "Hands down the best experience I have had with {keyword} in years. Highly recommended!",
            "Outstanding performance on {keyword}! Exceeded my expectations completely.",
            "So glad I switched to {keyword}! Everything runs smoothly without any lag."
        ]
        
        self.negative_templates = [
            "The application keeps crashing every time I open {keyword}. Terrible update!",
            "Extremely disappointed with {keyword}. Customer support is completely non-responsive.",
            "Worst service outage ever with {keyword}! Production pipeline is completely broken.",
            "Major bug discovered in {keyword} login workflow. Completely unusable!",
            "Sudden price increase for {keyword} without any new value. Frustrating experience!"
        ]
        
        self.neutral_templates = [
            "The company published a technical update regarding {keyword} today.",
            "Checking out the latest documentation and release notes for {keyword}.",
            "Quarterly developer discussion scheduled for {keyword} next Tuesday.",
            "Reviewing the user feedback and metrics for {keyword} across all regions.",
            "System logs registered 500 requests per minute on the {keyword} endpoint."
        ]

        self.sources = ["Twitter/X", "NewsAPI", "Reddit", "Public Review Forum"]

    def fetch_posts(self, keyword: str = "technology", limit: int = 10) -> List[Dict[str, Any]]:
        posts = []
        for _ in range(limit):
            # 40% positive, 40% negative, 20% neutral to ensure realistic alert triggers
            rand_val = random.random()
            if rand_val < 0.40:
                text_template = random.choice(self.positive_templates)
                expected_sentiment = "positive"
            elif rand_val < 0.80:
                text_template = random.choice(self.negative_templates)
                expected_sentiment = "negative"
            else:
                text_template = random.choice(self.neutral_templates)
                expected_sentiment = "neutral"

            text = text_template.format(keyword=keyword)
            src = random.choice(self.sources)
            post_id = f"demo_{uuid.uuid4().hex[:10]}"
            
            post = self.create_normalized_post(
                post_id=post_id,
                source=f"DEMO ({src})",
                text=text,
                keyword=keyword,
                created_at=datetime.now(timezone.utc).isoformat(),
                metadata={"is_demo": True, "expected_sentiment": expected_sentiment}
            )
            posts.append(post)

        logger.debug(f"Generated {len(posts)} DEMO posts for keyword '{keyword}'")
        return posts
