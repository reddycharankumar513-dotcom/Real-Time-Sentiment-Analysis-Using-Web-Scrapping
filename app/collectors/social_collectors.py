from typing import List, Dict, Any
from datetime import datetime, timezone
import hashlib
import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup

from app.collectors.base_collector import BaseCollector
from app.collectors.demo_collector import DemoCollector
from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger("social_collectors")
demo_fallback = DemoCollector()

class XCollector(BaseCollector):
    """Collector for Twitter/X platform via Tweepy."""
    def __init__(self):
        super().__init__(name="X/Twitter")
        self.api_key = settings.X_API_KEY
        self.client = None
        if self.api_key:
            try:
                import tweepy
                self.client = tweepy.Client(bearer_token=self.api_key)
                logger.info("Initialized Tweepy X client successfully.")
            except Exception as e:
                logger.warning(f"Failed to initialize Tweepy client: {e}")

    def fetch_posts(self, keyword: str, limit: int = 10) -> List[Dict[str, Any]]:
        if not self.client:
            logger.info("X API credentials missing or invalid. Falling back to DEMO data.")
            return demo_fallback.fetch_posts(keyword=keyword, limit=limit)
        try:
            response = self.client.search_recent_tweets(query=f"{keyword} -is:retweet lang:en", max_results=min(limit, 100))
            posts = []
            if response.data:
                for tweet in response.data:
                    posts.append(self.create_normalized_post(
                        post_id=str(tweet.id),
                        source="X/Twitter",
                        text=tweet.text,
                        keyword=keyword,
                        created_at=datetime.now(timezone.utc).isoformat(),
                        metadata={"is_demo": False}
                    ))
            return posts
        except Exception as e:
            logger.error(f"X API fetch error: {e}. Falling back to DEMO mode.")
            return demo_fallback.fetch_posts(keyword=keyword, limit=limit)


class NewsCollector(BaseCollector):
    """Collector for global news via NewsAPI."""
    def __init__(self):
        super().__init__(name="NewsAPI")
        self.api_key = settings.NEWS_API_KEY

    def fetch_posts(self, keyword: str, limit: int = 10) -> List[Dict[str, Any]]:
        if not self.api_key:
            logger.info("NewsAPI key missing. Falling back to DEMO data.")
            return demo_fallback.fetch_posts(keyword=keyword, limit=limit)
        try:
            url = f"https://newsapi.org/v2/everything?q={keyword}&language=en&pageSize={limit}&apiKey={self.api_key}"
            res = requests.get(url, timeout=5)
            if res.status_code == 200:
                articles = res.json().get("articles", [])
                posts = []
                for art in articles:
                    title_desc = f"{art.get('title', '')}. {art.get('description', '')}"
                    posts.append(self.create_normalized_post(
                        post_id=art.get("url", ""),
                        source=f"NewsAPI ({art.get('source', {}).get('name', 'News')})",
                        text=title_desc,
                        keyword=keyword,
                        created_at=art.get("publishedAt", datetime.now(timezone.utc).isoformat()),
                        metadata={"url": art.get("url"), "author": art.get("author")}
                    ))
                return posts
            else:
                logger.warning(f"NewsAPI returned HTTP {res.status_code}. Falling back to DEMO data.")
                return demo_fallback.fetch_posts(keyword=keyword, limit=limit)
        except Exception as e:
            logger.error(f"NewsAPI fetch error: {e}. Falling back to DEMO data.")
            return demo_fallback.fetch_posts(keyword=keyword, limit=limit)


class RedditCollector(BaseCollector):
    """Collector for Reddit posts via PRAW API."""
    def __init__(self):
        super().__init__(name="Reddit")
        self.client_id = settings.REDDIT_CLIENT_ID
        self.client_secret = settings.REDDIT_CLIENT_SECRET
        self.reddit = None
        if self.client_id and self.client_secret:
            try:
                import praw
                self.reddit = praw.Reddit(
                    client_id=self.client_id,
                    client_secret=self.client_secret,
                    user_agent="SentimentApp/1.0"
                )
                logger.info("Initialized PRAW Reddit client successfully.")
            except Exception as e:
                logger.warning(f"Failed to initialize PRAW Reddit client: {e}")

    def fetch_posts(self, keyword: str, limit: int = 10) -> List[Dict[str, Any]]:
        if not self.reddit:
            logger.info("Reddit credentials missing. Falling back to DEMO data.")
            return demo_fallback.fetch_posts(keyword=keyword, limit=limit)
        try:
            posts = []
            for submission in self.reddit.subreddit("all").search(keyword, limit=limit):
                text_content = f"{submission.title}. {submission.selftext}"
                posts.append(self.create_normalized_post(
                    post_id=str(submission.id),
                    source="Reddit",
                    text=text_content,
                    keyword=keyword,
                    created_at=datetime.fromtimestamp(submission.created_utc, timezone.utc).isoformat(),
                    metadata={"score": submission.score, "num_comments": submission.num_comments}
                ))
            return posts
        except Exception as e:
            logger.error(f"Reddit API fetch error: {e}. Falling back to DEMO data.")
            return demo_fallback.fetch_posts(keyword=keyword, limit=limit)


class WebScraperCollector(BaseCollector):
    """Permitted public web scraper for tech headlines and public review feeds using BeautifulSoup."""
    def __init__(self):
        super().__init__(name="PublicWebScraper")

    def fetch_posts(self, keyword: str, limit: int = 10) -> List[Dict[str, Any]]:
        try:
            # Scrape public news RSS / HTML feed safely respecting terms
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            url = f"https://news.google.com/rss/search?q={keyword}&hl=en-US&gl=US&ceid=US:en"
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code == 200:
                posts = []
                try:
                    root = ET.fromstring(resp.content)
                    items = root.findall(".//item")[:limit]
                    for idx, item in enumerate(items):
                        title = item.findtext("title") or "No title"
                        pub_date = item.findtext("pubDate")
                        link = item.findtext("link") or ""
                        digest = hashlib.md5(title.encode("utf-8")).hexdigest()[:10]
                        posts.append(self.create_normalized_post(
                            post_id=f"rss_{digest}_{idx}",
                            source="GoogleNewsRSS",
                            text=title,
                            keyword=keyword,
                            created_at=pub_date or datetime.now(timezone.utc).isoformat(),
                            metadata={"link": link, "is_demo": False}
                        ))
                except ET.ParseError:
                    soup = BeautifulSoup(resp.content, "html.parser")
                    items = soup.find_all("item")[:limit]
                    for idx, item in enumerate(items):
                        title = item.find("title").text if item.find("title") else "No title"
                        pub_date = item.find("pubdate").text if item.find("pubdate") else None
                        digest = hashlib.md5(title.encode("utf-8")).hexdigest()[:10]
                        posts.append(self.create_normalized_post(
                            post_id=f"rss_{digest}_{idx}",
                            source="GoogleNewsRSS",
                            text=title,
                            keyword=keyword,
                            created_at=pub_date or datetime.now(timezone.utc).isoformat(),
                            metadata={"link": "", "is_demo": False}
                        ))
                return posts if posts else demo_fallback.fetch_posts(keyword=keyword, limit=limit)
            else:
                logger.warning(f"Web scraper returned status code {resp.status_code}. Using DEMO fallback.")
                return demo_fallback.fetch_posts(keyword=keyword, limit=limit)
        except Exception as e:
            logger.error(f"Web scraper error: {e}. Falling back to DEMO data.")
            return demo_fallback.fetch_posts(keyword=keyword, limit=limit)
