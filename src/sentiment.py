"""Audience comment sentiment with a Hugging Face Transformers pipeline.

Model: cardiffnlp/twitter-roberta-base-sentiment-latest (RoBERTa fine-tuned on ~124M tweets,
good fit for short social-media text). Falls back to a small lexicon scorer if unavailable.
"""
from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd

HF_SENTIMENT_MODEL = os.getenv("SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest")

POS = {"love", "amazing", "good", "great", "helpful", "stylish", "so good", "thanks", "😍", "needed", "awesome", "best"}
NEG = {"meh", "overrated", "clickbait", "not worth", "too many ads", "bad", "boring", "worst", "not useful"}


@lru_cache(maxsize=1)
def _pipe():
    if os.getenv("FORCE_TFIDF") == "1":
        return None
    try:
        from transformers import pipeline
        return pipeline("sentiment-analysis", model=HF_SENTIMENT_MODEL, truncation=True)
    except Exception:
        return None


def model_name() -> str:
    return HF_SENTIMENT_MODEL if _pipe() is not None else "lexicon (fallback)"


def _lexicon(text: str) -> tuple[str, float]:
    t = text.lower()
    p = sum(w in t for w in POS)
    n = sum(w in t for w in NEG)
    if n > p:
        return "negative", 0.7
    if p > n:
        return "positive", 0.7
    return "neutral", 0.6


def classify(texts: list[str]) -> list[tuple[str, float]]:
    pipe = _pipe()
    if pipe is None:
        return [_lexicon(t) for t in texts]
    res = pipe(texts, batch_size=32)
    return [(r["label"].lower(), round(float(r["score"]), 3)) for r in res]


def comment_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Explode the ' | '-separated top_comments column and classify each comment."""
    if "top_comments" not in df:
        return pd.DataFrame(columns=["post_id", "topic", "comment", "sentiment", "confidence"])
    rows = []
    for _, r in df.iterrows():
        for c in str(r["top_comments"]).split(" | "):
            if c.strip():
                rows.append({"post_id": r["post_id"], "topic": r.get("topic", ""), "week": r["week"], "comment": c.strip()})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    labels = classify(out["comment"].tolist())
    out["sentiment"] = [l for l, _ in labels]
    out["confidence"] = [s for _, s in labels]
    return out
