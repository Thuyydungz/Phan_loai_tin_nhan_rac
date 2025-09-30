from typing import Literal, Tuple
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

VectorizerName = Literal['bow', 'tfidf']

def build_vectorizer(name: VectorizerName, max_features: int = 20000, ngram_range: Tuple[int, int] = (1, 2)):
    if name == 'bow':
        return CountVectorizer(max_features=max_features, ngram_range=ngram_range)
    if name == 'tfidf':
        return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    raise ValueError(f"Unknown vectorizer: {name}")