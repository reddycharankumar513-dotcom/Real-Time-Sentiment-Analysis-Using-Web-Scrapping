import pytest
from app.preprocessing.text_cleaner import clean_text

def test_clean_text_basic():
    raw = "Great product! Check it out at https://example.com @user #awesome 123 😊"
    cleaned = clean_text(raw)
    
    assert "https" not in cleaned
    assert "@user" not in cleaned
    assert "123" not in cleaned
    assert "great" in cleaned or "product" in cleaned
    assert "awesome" in cleaned

def test_clean_text_hashtags():
    raw = "Loving the #update and #features!"
    cleaned = clean_text(raw)
    assert "update" in cleaned
    assert "feature" in cleaned or "features" in cleaned
    assert "#" not in cleaned

def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text(None) == ""
