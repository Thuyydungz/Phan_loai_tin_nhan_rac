from pathlib import Path
import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from src.preprocess import normalize_text

df = pd.read_csv('data/train.csv')
df['text_norm'] = df['sms'].map(normalize_text)

X_tr, X_te, y_tr, y_te = train_test_split(
    df['text_norm'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)
vec = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
Xtr = vec.fit_transform(X_tr)
clf = MultinomialNB().fit(Xtr, y_tr)

Path('artifacts').mkdir(exist_ok=True)
joblib.dump(clf, 'artifacts/best_model.joblib')
joblib.dump(vec, 'artifacts/vectorizer.joblib')
print('Saved artifacts.')
