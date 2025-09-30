import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.features import build_vectorizer
from src.preprocess import normalize_text
from src.data import load_local_csvs


MODELS = {
    "nb": MultinomialNB,
    "knn": KNeighborsClassifier,
    "dt": DecisionTreeClassifier,
}
def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {"accuracy": acc, "precision": pr, "recall": rc, "f1": f1}


def short_hyperparams(name: str, clf) -> str:
    if name == "knn":
        return f"n_neighbors={getattr(clf, 'n_neighbors', None)}"
    if name == "dt":
        return f"random_state={getattr(clf, 'random_state', None)}"
    if name == "nb":
        return "default"
    return ""


def plot_confusion(y_true, y_pred, out_path: Path, labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    plt.figure(figsize=(4, 3))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["bow", "tfidf"], default="tfidf")
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()),
                        default=["nb", "knn", "dt"])
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--artifacts", type=str, default="artifacts")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--label-col", type=str, default=None)
    parser.add_argument("--text-col", type=str, default=None)
    args = parser.parse_args()

    art_dir = Path(args.artifacts)
    art_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df_train, df_test = load_local_csvs(args.data_dir)
    lower_cols = {c.lower(): c for c in df_train.columns}
    label_col = args.label_col or lower_cols.get("label", lower_cols.get("target"))
    text_col = args.text_col or lower_cols.get("text", lower_cols.get("message"))

    if label_col is None or text_col is None:
        raise ValueError(f"Không xác định được cột label/text. Columns: {list(df_train.columns)}")

    # Normalize
    df_train["text_norm"] = df_train[text_col].map(normalize_text)
    if df_test is not None and text_col in df_test.columns:
        df_test["text_norm"] = df_test[text_col].map(normalize_text)
    
    # Split
    if df_test is None or label_col not in df_test.columns:
        df_tr, df_te = train_test_split(
            df_train[[label_col, "text_norm"]],
            test_size=args.test_size,
            random_state=42,
            stratify=df_train[label_col],
        )
    else:
        df_tr = df_train[[label_col, "text_norm"]].copy()
        df_te = df_test[[label_col, "text_norm"]].copy()

    # Features
    vectorizer = build_vectorizer(args.features)
    X_train = vectorizer.fit_transform(df_tr["text_norm"])
    X_test = vectorizer.transform(df_te["text_norm"])
    y_train = df_tr[label_col].values
    y_test = df_te[label_col].values

    # Train loop
    results = []
    best = {"name": None, "f1": -1.0, "clf": None}
    for name in args.models:
        Clf = MODELS[name]
        if name == "knn":
            clf = Clf(n_neighbors=5)
        elif name == "dt":
            clf = Clf(random_state=42)
        else:
            clf = Clf()

        t0 = time.time()
        clf.fit(X_train, y_train)
        train_time_s = time.time() - t0

        y_pred = clf.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        results.append({
            "model": name,
            "features": args.features,
            "hyperparams": short_hyperparams(name, clf),
            "train_time_s": round(train_time_s, 4),
            **metrics,
        })

        if metrics["f1"] > best["f1"]:
            best = {"name": name, "f1": metrics["f1"], "clf": clf, "y_pred": y_pred}
            
    # Persist best model and vectorizer
    joblib.dump(best["clf"], art_dir / "best_model.joblib")
    joblib.dump(vectorizer, art_dir / "vectorizer.joblib")
    pd.DataFrame(results).to_csv(art_dir / "results.csv", index=False)

    # Detailed report and confusion matrix
    best_y_pred = best["y_pred"]
    report = classification_report(y_test, best_y_pred, output_dict=True, zero_division=0)
    with open(art_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    labels_sorted = sorted(pd.unique(pd.concat([pd.Series(y_train), pd.Series(y_test)], ignore_index=True)))
    plot_confusion(y_test, best_y_pred, art_dir / "confusion_matrix.png", labels=labels_sorted)

    print("Best model:", best["name"])
    print(pd.DataFrame(results).sort_values("f1", ascending=False))


if __name__ == "__main__":
    main()