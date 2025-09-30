import re, string
from typing import List
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import html

_STOPWORDS = set(stopwords.words('english'))
_PUNCT_TABLE = str.maketrans('', '', string.punctuation)

# Bảng viết tắt
ABBREVIATIONS = {
    'wtf': 'what the f***',
    'lol': 'laughing out loud',
    'omg': 'oh my god',
    'ur': 'your',
    'u': 'you',
    'r': 'are',
    'txt': 'text',
    'msg': 'message'
}

def normalize_text(text: str) -> str:
    # Decode HTML entities
    text = html.unescape(text)

    # Mask phone numbers
    text = re.sub(r'\b0\d{10}\b', 'PHONE_NUMBER', text)
    text = re.sub(r'\b0\d{4}\s\d{6}\b', 'PHONE_NUMBER', text)

    # Mask URLs
    text = re.sub(r'http[s]?://\S+|www\.\S+', 'URL', text)

    # Lowercase
    text = text.lower()

    # Expand abbreviations
    words = text.split()
    expanded = [ABBREVIATIONS.get(w, w) for w in words]
    text = ' '.join(expanded)

    # Fix typo
    text = re.sub(r'\bish\b', 'fish', text)

    # Remove punctuation
    text = text.translate(_PUNCT_TABLE)

    # Replace numbers
    text = re.sub(r"\d+", " ", text)

    # Clean whitespace
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    tokens = word_tokenize(text)
    return [t for t in tokens if t not in _STOPWORDS]
