import re
import string

import os
import re
import string

_FALLBACK_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "you", "your", "yours", "yourself", "yourselves"
}

# Try importing NLTK, gracefully fall back if unavailable or in serverless runtime
HAS_NLTK = False
_lemmatizer = None
_stop_words = _FALLBACK_STOP_WORDS

if not os.getenv("VERCEL"):
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize

        def _ensure_nltk_resource(resource_path: str, download_name: str):
            try:
                nltk.data.find(resource_path)
            except LookupError:
                nltk.download(download_name, quiet=True)

        def _initialize_nltk():
            _ensure_nltk_resource('corpora/stopwords', 'stopwords')
            _ensure_nltk_resource('tokenizers/punkt', 'punkt')
            _ensure_nltk_resource('tokenizers/punkt_tab', 'punkt_tab')
            _ensure_nltk_resource('corpora/wordnet', 'wordnet')

        _initialize_nltk()
        _lemmatizer = WordNetLemmatizer()
        _stop_words = set(stopwords.words('english'))
        HAS_NLTK = True
    except Exception:
        HAS_NLTK = False
        _lemmatizer = None
        _stop_words = _FALLBACK_STOP_WORDS

# Standard Regex Patterns
URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
MENTION_PATTERN = re.compile(r'@\w+')
HASHTAG_PATTERN = re.compile(r'#(\w+)')
NUMBER_PATTERN = re.compile(r'\d+')
EMOJI_PATTERN = re.compile(r'[^\x00-\x7F]+')

def clean_text(text: str) -> str:
    """
    Standardized NLP Text Cleaner (Train/Serve Symmetry).
    Steps:
    1. Lowercase conversion
    2. URL removal
    3. Mention removal
    4. Hashtag symbol removal (retaining the hashtag word)
    5. Punctuation removal
    6. Emoji handling
    7. Number removal
    8. Tokenization
    9. Stopword removal
    10. Lemmatization
    """
    if not text or not isinstance(text, str):
        return ""
    
    # 1. Lowercase conversion
    text = text.lower()
    
    # 2. URL removal
    text = URL_PATTERN.sub('', text)
    
    # 3. Mention removal
    text = MENTION_PATTERN.sub('', text)
    
    # 4. Hashtag symbol removal while retaining the hashtag word
    text = HASHTAG_PATTERN.sub(r'\1', text)
    
    # 6. Emoji handling (strip non-ascii emoji characters safely)
    text = EMOJI_PATTERN.sub(' ', text)
    
    # 7. Number handling (remove numbers)
    text = NUMBER_PATTERN.sub('', text)
    
    # 5. Punctuation removal
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 8. Tokenization
    if HAS_NLTK:
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
    else:
        tokens = text.split()

    # 9. Stopword removal & 10. Lemmatization
    cleaned_tokens = []
    for token in tokens:
        if token not in _stop_words and len(token) > 1:
            if HAS_NLTK and _lemmatizer:
                try:
                    token = _lemmatizer.lemmatize(token)
                except Exception:
                    pass
            cleaned_tokens.append(token)
            
    return " ".join(cleaned_tokens)
