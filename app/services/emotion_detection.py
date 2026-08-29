from typing import Dict, Any

class EmotionDetector:
    """
    Optional Emotion Detection Module.
    Classifies text into fine-grained emotion states: happy, angry, sad, fear, surprise, disgust, neutral.
    Designed so core pipeline operates independently without hard dependencies.
    """
    def __init__(self):
        self.keywords = {
            "angry": ["crash", "terrible", "worst", "rage", "furious", "outage", "hate", "unusable"],
            "happy": ["love", "amazing", "great", "excellent", "best", "smooth", "awesome", "fantastic"],
            "sad": ["disappointed", "corrupted", "regret", "broken", "unfortunate", "lost"],
            "fear": ["breach", "vulnerability", "leak", "warning", "concern", "risk"],
            "surprise": ["incredible", "unexpected", "wow", "unbelievable", "blown away"],
            "disgust": ["awful", "horrible", "waste", "useless", "scam"]
        }

    def detect_emotion(self, text: str) -> Dict[str, Any]:
        if not text:
            return {"emotion": "neutral", "confidence": 0.50}

        lower_text = text.lower()
        matched_scores = {}
        for emotion, terms in self.keywords.items():
            score = sum(1 for term in terms if term in lower_text)
            if score > 0:
                matched_scores[emotion] = score

        if not matched_scores:
            return {"emotion": "neutral", "confidence": 0.60}

        best_emotion = max(matched_scores, key=matched_scores.get)
        confidence = min(0.60 + (matched_scores[best_emotion] * 0.15), 0.95)

        return {
            "emotion": best_emotion,
            "confidence": round(confidence, 2)
        }

emotion_detector = EmotionDetector()
