from abc import ABC, abstractmethod
from typing import List, Dict, Any
from datetime import datetime, timezone
import uuid

class BaseCollector(ABC):
    """
    Abstract base class for all data collectors.
    Ensures normalized output schema across all data sources.
    """
    def __init__(self, name: str):
        self.name = name

    def create_normalized_post(
        self,
        post_id: str,
        source: str,
        text: str,
        keyword: str,
        created_at: str = None,
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Creates a standardized dictionary matching system ingestion schema.
        """
        if not created_at:
            created_at = datetime.now(timezone.utc).isoformat()

        return {
            "post_id": str(post_id or uuid.uuid4().hex[:12]),
            "source": str(source or self.name),
            "text": str(text or "").strip(),
            "keyword": str(keyword or "general").lower(),
            "created_at": created_at,
            "metadata": metadata or {}
        }

    @abstractmethod
    def fetch_posts(self, keyword: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Fetches up to `limit` posts for the given `keyword`.
        Must return a list of normalized post dictionaries.
        """
        pass
