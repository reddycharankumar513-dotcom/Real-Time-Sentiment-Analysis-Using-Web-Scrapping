from typing import List, Dict, Any
from collections import Counter
from app.preprocessing.text_cleaner import clean_text

def extract_top_topics(texts: List[str], top_n: int = 10) -> List[Dict[str, Any]]:
    """
    Extracts top frequent terms/topics from a collection of text messages.
    Primarily used for inspecting negative posts to pinpoint customer pain points.
    """
    if not texts:
        return []

    words = []
    for t in texts:
        cleaned = clean_text(t)
        words.extend(cleaned.split())

    counts = Counter(words)
    top_items = counts.most_common(top_n)

    return [{"topic": word, "frequency": freq} for word, freq in top_items]
