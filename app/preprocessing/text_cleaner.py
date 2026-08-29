import re
import string

# Try importing NLTK, gracefully fall back if unavailable
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    def _initialize_nltk():
        try:
            stopwords.words('english')
        except Exception:
            nltk.download('stopwords', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt')
        except Exception:
            nltk.download('punkt', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except Exception:
            nltk.download('punkt_tab', quiet=True)
        try:
            nltk.data.find('corpora/wordnet')
        except Exception:
            nltk.download('wordnet', quiet=True)

    _initialize_nltk()
    _lemmatizer = WordNetLemmatizer()
    try:
        _stop_words = set(stopwords.words('english'))
    except Exception:
        _stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or", "it", "this", "that", "with", "as", "by", "from", "be"}
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False
    _lemmatizer = None
    _stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or", "it", "this", "that", "with", "as", "by", "from", "be", "has", "have", "had", "do", "does", "did", "will", "would", "shall", "should"}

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
