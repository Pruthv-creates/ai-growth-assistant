"""Keyword extraction, topic keywords, and hashtag performance analysis."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocess import STOPWORDS, clean_text

STOP = list(STOPWORDS | {"₹"})


def tfidf_keywords(texts: list[str], top_n: int = 20) -> pd.DataFrame:
    """Corpus-level keywords ranked by summed TF-IDF weight (unigrams + bigrams)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=STOP, min_df=2, sublinear_tf=True)
    X = vec.fit_transform([clean_text(t) for t in texts])
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(-scores)[:top_n]
    return pd.DataFrame({"keyword": terms[order], "score": scores[order].round(3)})


def keybert_style(text: str, embedder, top_n: int = 5, diversity: float = 0.5) -> list[tuple[str, float]]:
    """KeyBERT-style keyphrase extraction: embed candidate n-grams, rank by similarity to the
    document embedding, and diversify with Maximal Marginal Relevance (MMR)."""
    doc = clean_text(text)
    if not doc:
        return []
    try:
        cv = CountVectorizer(ngram_range=(1, 3), stop_words=STOP).fit([doc])
    except ValueError:
        return []
    cands = list(cv.get_feature_names_out())
    if not cands:
        return []
    doc_vec = embedder.encode([doc])[0]
    cand_vecs = embedder.encode(cands)
    sim_doc = cand_vecs @ doc_vec
    sim_cc = cand_vecs @ cand_vecs.T

    selected = [int(np.argmax(sim_doc))]
    remaining = [i for i in range(len(cands)) if i != selected[0]]
    while remaining and len(selected) < top_n:
        mmr = [(1 - diversity) * sim_doc[i] - diversity * max(sim_cc[i][selected]) for i in remaining]
        best = remaining[int(np.argmax(mmr))]
        selected.append(best)
        remaining.remove(best)
    return [(cands[i], round(float(sim_doc[i]), 3)) for i in selected]


def hashtag_performance(df: pd.DataFrame, min_uses: int = 3) -> pd.DataFrame:
    """Per-hashtag usage and engagement lift vs. the account's average engagement rate."""
    acct_er = df["engagement_rate"].mean()
    rows = []
    exploded = df[["hashtags", "engagement_rate", "reach", "saves"]].explode("hashtags").dropna(subset=["hashtags"])
    for tag, g in exploded.groupby("hashtags"):
        if len(g) < min_uses:
            continue
        rows.append({
            "hashtag": f"#{tag}",
            "uses": len(g),
            "avg_engagement_rate": round(g["engagement_rate"].mean(), 4),
            "avg_reach": int(g["reach"].mean()),
            "avg_saves": int(g["saves"].mean()),
            "lift_vs_account": round(g["engagement_rate"].mean() / acct_er, 2),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("lift_vs_account", ascending=False).reset_index(drop=True)


def hashtag_cooccurrence(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    pairs = Counter()
    for tags in df["hashtags"]:
        t = sorted(set(tags))
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                pairs[(t[i], t[j])] += 1
    return pd.DataFrame(
        [{"pair": f"#{a} + #{b}", "count": c} for (a, b), c in pairs.most_common(top_n)]
    )


def suggest_hashtags(draft: str, df: pd.DataFrame, post_vecs: np.ndarray, embedder,
                     hashtag_stats: pd.DataFrame, k_posts: int = 10, n: int = 8) -> pd.DataFrame:
    """Recommend hashtags for a draft caption: find semantically similar past posts, then score
    their hashtags by similarity x performance lift."""
    q = embedder.encode([draft])[0]
    sims = post_vecs @ q
    top = np.argsort(-sims)[:k_posts]
    lift = dict(zip(hashtag_stats["hashtag"], hashtag_stats["lift_vs_account"])) if not hashtag_stats.empty else {}
    scores: Counter = Counter()
    for i in top:
        for tag in df.iloc[i]["hashtags"]:
            h = f"#{tag}"
            scores[h] += float(sims[i]) * lift.get(h, 1.0)
    rows = [{"hashtag": h, "score": round(s, 3), "lift_vs_account": lift.get(h, None)} for h, s in scores.most_common(n)]
    return pd.DataFrame(rows)
