import pytest
from app.alerts.alert_engine import AlertEngine

def test_alert_engine_threshold():
    engine = AlertEngine()
    engine.threshold = 40.0
    engine.cooldown_seconds = 60

    stats = {
        "total_posts": 10,
        "negative_pct": 50.0
    }

    initial_alert_count = len(engine.recent_alerts)
    engine.evaluate_stats(stats, keyword="test_keyword")
    
    assert len(engine.recent_alerts) == initial_alert_count + 1
    assert engine.recent_alerts[0]["negative_percentage"] == 50.0

def test_alert_cooldown():
    engine = AlertEngine()
    engine.threshold = 40.0
    engine.cooldown_seconds = 3600
    
    stats = {"total_posts": 10, "negative_pct": 60.0}
    engine.evaluate_stats(stats, keyword="test_keyword")
    count_after_first = len(engine.recent_alerts)

    # Immediately evaluate again - should be suppressed by cooldown
    engine.evaluate_stats(stats, keyword="test_keyword")
    assert len(engine.recent_alerts) == count_after_first
