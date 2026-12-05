"""Reproduce the notebook model and save a deployable sklearn pipeline."""

from __future__ import annotations

import hashlib
import html
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "pc"
MODEL_DIR = ROOT / "models"
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
CLASS_NAMES = ["negative", "neutral", "positive"]
CLASS_IDS = list(range(len(CLASS_NAMES)))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_review(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_split(name: str) -> pd.DataFrame:
    files = sorted(DATA_DIR.glob(f"{name}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {name} parquet files found in {DATA_DIR}")
    frame = pd.concat((pd.read_parquet(file) for file in files), ignore_index=True)
    return frame[frame["review_language"].eq("ru")].copy()


def preprocess(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.dropna(subset=["review_text", "review_sentiment"]).copy()
    frame["review_text"] = frame["review_text"].map(clean_review)
    frame["review_sentiment"] = frame["review_sentiment"].str.strip().str.lower()
    frame = frame[frame["review_text"].ne("")].copy()
    frame["_key"] = frame["review_text"].str.casefold()
    return frame


def metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
        ),
        "neutral_f1": float(
            f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)
        ),
    }


def main() -> None:
    source_files = {
        name: next(iter(sorted(DATA_DIR.glob(f"{name}-*.parquet"))), None)
        for name in ("train", "validation", "test")
    }
    raw = {name: load_split(name) for name in source_files}
    splits = {name: preprocess(frame) for name, frame in raw.items()}

    combined = pd.concat(splits.values(), ignore_index=True)
    if not combined["review_sentiment"].isin(LABEL_MAP).all():
        raise ValueError("Unknown sentiment labels detected")
    if combined.groupby("_key")["review_sentiment"].nunique().gt(1).any():
        raise ValueError("Identical texts with conflicting labels detected")

    train = splits["train"].drop_duplicates("_key")
    validation = splits["validation"].drop_duplicates("_key")
    test = splits["test"].drop_duplicates("_key")
    validation = validation[~validation["_key"].isin(train["_key"])]
    test = test[~test["_key"].isin(pd.concat([train["_key"], validation["_key"]]))]

    movie_sets = [set(frame["movie_id"].dropna()) for frame in (train, validation, test)]
    if movie_sets[0] & movie_sets[1] or movie_sets[0] & movie_sets[2] or movie_sets[1] & movie_sets[2]:
        raise ValueError("Movie IDs overlap between splits")

    X_train = train["review_text"]
    y_train = train["review_sentiment"].map(LABEL_MAP)
    X_validation = validation["review_text"]
    y_validation = validation["review_sentiment"].map(LABEL_MAP)
    X_test = test["review_text"]
    y_test = test["review_sentiment"].map(LABEL_MAP)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_validation_tfidf = vectorizer.transform(X_validation)

    candidates: list[dict] = []
    classifiers: dict[str, LogisticRegression] = {}
    for weight in (1, 2, 4, 8, "balanced"):
        class_weight = "balanced" if weight == "balanced" else {0: 1, 1: weight, 2: 1}
        classifier = LogisticRegression(
            C=1.0, class_weight=class_weight, max_iter=1000, random_state=42
        )
        classifier.fit(X_train_tfidf, y_train)
        predicted = classifier.predict(X_validation_tfidf)
        result = {"weight": weight, **metrics(y_validation, predicted)}
        candidates.append(result)
        classifiers[str(weight)] = classifier

    best = max(candidates, key=lambda item: item["macro_f1"])
    model = Pipeline(
        [("tfidf", vectorizer), ("classifier", classifiers[str(best["weight"])])]
    )
    validation_pred = model.predict(X_validation)
    test_pred = model.predict(X_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "movie_sentiment_pipeline.joblib"
    joblib.dump(model, model_path)

    reloaded = joblib.load(model_path)
    if not (reloaded.predict(X_test) == test_pred).all():
        raise RuntimeError("Reloaded model predictions differ from the original")

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "tfidf_logistic_regression_3class_ru",
        "classes": CLASS_NAMES,
        "label_map": LABEL_MAP,
        "selected_class_weight": best["weight"],
        "selection_metric": "validation_macro_f1",
        "pipeline": repr(model),
        "data": {
            "source": "yeshpanovrustem/100k_movie_reviews_from_kz",
            "config": "pc",
            "language": "ru",
            "rows_after_preprocessing": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
            },
            "sha256": {
                name: sha256(path) for name, path in source_files.items() if path is not None
            },
        },
        "validation_candidates": candidates,
        "metrics": {
            "validation": metrics(y_validation, validation_pred),
            "test": metrics(y_test, test_pred),
            "test_classification_report": classification_report(
                y_test,
                test_pred,
                labels=CLASS_IDS,
                target_names=CLASS_NAMES,
                output_dict=True,
                zero_division=0,
            ),
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "artifact_sha256": sha256(model_path),
        "round_trip_verified": True,
    }
    metadata_path = MODEL_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps({
        "model": str(model_path),
        "metadata": str(metadata_path),
        "selected_class_weight": best["weight"],
        "validation": metadata["metrics"]["validation"],
        "test": metadata["metrics"]["test"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
