"""End-to-end pipeline: raw (possibly messy) posts CSV -> clean -> NLP -> analytics bundle.

    raw CSV ─► [0] cleaning (src/cleaning.py) ─► [1] preprocess ─► [2] embeddings ─► topics/trends,
               hashtags, sentiment ─► knowledge base for RAG
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import cleaning, keywords, sentiment, trends
from .embeddings import Embedder
from .preprocess import preprocess_df
from .rag import GrowthAssistant, build_documents


@dataclass
class Bundle:
    df: pd.DataFrame
    embedder: Embedder
    post_vecs: np.ndarray
    cluster_info: dict
    trends: pd.DataFrame
    hashtags: pd.DataFrame
    times: dict
    sentiment: pd.DataFrame
    docs: list[dict]
    cleaning: cleaning.CleanResult | None = None


def build(raw: pd.DataFrame, k: int | None = None, mapping: dict | None = None) -> Bundle:
    cleaned = cleaning.clean(raw, mapping)
    df = preprocess_df(cleaned.df)
    emb = Embedder(corpus_for_fallback=df["topic_text"].tolist())
    vecs = emb.encode(df["topic_text"].tolist())
    df, cinfo = trends.cluster_topics(df, vecs, k=k)
    tr = trends.trend_table(df)
    ht = keywords.hashtag_performance(df)
    times = trends.best_posting_times(df)
    sent = sentiment.comment_sentiment(df)
    docs = build_documents(df, tr, ht, times, sent)
    return Bundle(df, emb, vecs, cinfo, tr, ht, times, sent, docs, cleaned)


def build_from_bytes(data: bytes, k: int | None = None, mapping: dict | None = None) -> Bundle:
    raw, enc = cleaning.read_csv_bytes(data)
    b = build(raw, k=k, mapping=mapping)
    if enc != "utf-8":
        b.cleaning.log.insert(0, {"step": "Read file", "detail": f"File wasn't UTF-8; read it as {enc}.", "rows": None})
    return b


def make_assistant(b: Bundle, llm=None) -> GrowthAssistant:
    return GrowthAssistant(b.docs, b.embedder, llm=llm)


def centroids_by_status(b: Bundle) -> dict:
    out = {}
    for status, key in (("Rising", "rising"), ("Declining", "declining")):
        ids = b.trends[b.trends["status"].str.contains(status)]["cluster"].tolist()
        if ids:
            c = b.cluster_info["centroids"][ids]
            out[key] = c / np.linalg.norm(c, axis=1, keepdims=True)
    return out
