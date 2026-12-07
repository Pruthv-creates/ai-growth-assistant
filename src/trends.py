"""Topic discovery + trend detection with embeddings and clustering.

1. Embed every caption.
2. KMeans over the embeddings; k picked by silhouette score.
3. Label each cluster with its most distinctive TF-IDF terms (c-TF-IDF, BERTopic-style).
4. For each cluster, fit a line through weekly engagement rate and compare recent vs earlier
   performance -> Rising / Stable / Declining.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from .preprocess import STOPWORDS

LABEL_TEXT = "clean_caption"  # caption words only (hashtag compounds make unreadable labels)


def choose_k(X: np.ndarray, k_min: int = 3, k_max: int = 8) -> tuple[int, dict]:
    scores = {}
    for k in range(k_min, min(k_max, len(X) - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        scores[k] = float(silhouette_score(X, labels, metric="cosine"))
    best = max(scores, key=scores.get)
    return best, scores


def _readable_label(ranked_terms, n: int = 3) -> str:
    """Top distinctive terms -> 'High Protein · Mumbai · Pune' (no numbers, no overlapping words)."""
    picked: list[str] = []
    for t in ranked_terms:
        if any(ch.isdigit() for ch in t):
            continue
        words = set(t.split())
        if any(words & set(p.split()) for p in picked):
            # prefer the longer phrase ("high protein" over "protein")
            overlap = [p for p in picked if words & set(p.split())]
            if len(t.split()) > 1 and all(set(p.split()) <= words for p in overlap):
                picked = [p for p in picked if p not in overlap] + [t]
            continue
        picked.append(t)
        if len(picked) == n:
            break
    return " · ".join(p.title() for p in picked) or "Misc"


def cluster_topics(df: pd.DataFrame, vecs: np.ndarray, k: int | None = None) -> tuple[pd.DataFrame, dict]:
    auto_k, sil = choose_k(vecs)  # scored even when k is fixed, so a manual k can be compared with auto
    k = k or auto_k
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(vecs)
    out = df.copy()
    out["cluster"] = km.labels_

    # c-TF-IDF: treat each cluster as one document, find its distinctive terms
    docs = out.groupby("cluster")[LABEL_TEXT].apply(" ".join)
    tf = TfidfVectorizer(ngram_range=(1, 2), stop_words=list(STOPWORDS), sublinear_tf=True)
    X = tf.fit_transform(docs.values)
    terms = tf.get_feature_names_out()
    labels = {}
    for row, cid in enumerate(docs.index):
        labels[cid] = _readable_label(terms[np.argsort(-X[row].toarray().ravel())[:12]])
    out["topic"] = out["cluster"].map(labels)
    return out, {"k": k, "auto_k": auto_k, "silhouette": sil, "labels": labels, "centroids": km.cluster_centers_}


def trend_table(df: pd.DataFrame, recent_weeks: int = 6) -> pd.DataFrame:
    """Per topic: weekly ER slope + recent vs earlier ER -> trend status."""
    weeks_sorted = sorted(df["week"].unique())
    cutoff = weeks_sorted[-recent_weeks] if len(weeks_sorted) > recent_weeks else weeks_sorted[0]
    rows = []
    for (cid, topic), g in df.groupby(["cluster", "topic"]):
        weekly = g.groupby("week")["engagement_rate"].mean()
        x = np.array([(w - weeks_sorted[0]).days / 7 for w in weekly.index], dtype=float)
        slope = float(np.polyfit(x, weekly.values, 1)[0]) if len(x) >= 3 else 0.0
        recent = g[g["week"] >= cutoff]["engagement_rate"].mean()
        earlier = g[g["week"] < cutoff]["engagement_rate"].mean()
        change = (recent / earlier - 1) if earlier and not np.isnan(recent) and not np.isnan(earlier) else 0.0
        if change > 0.15 and slope > 0:
            status = "🔥 Rising"
        elif change < -0.15 and slope < 0:
            status = "📉 Declining"
        else:
            status = "➖ Stable"
        rows.append({
            "cluster": int(cid),
            "topic": topic,
            "posts": len(g),
            "avg_engagement_rate": round(g["engagement_rate"].mean(), 4),
            "recent_er": round(float(recent), 4) if not np.isnan(recent) else None,
            "earlier_er": round(float(earlier), 4) if not np.isnan(earlier) else None,
            "recent_vs_earlier": f"{change:+.0%}",
            "weekly_slope": round(slope, 5),
            "status": status,
            "top_hashtags": ", ".join(
                f"#{t}" for t, _ in pd.Series([h for hs in g["hashtags"] for h in hs]).value_counts().head(4).items()
            ),
        })
    return pd.DataFrame(rows).sort_values("weekly_slope", ascending=False).reset_index(drop=True)


def best_posting_times(df: pd.DataFrame) -> dict:
    has_time = df["hour"].nunique() > 1
    by_hour = df.groupby("hour")["engagement_rate"].agg(["mean", "count"]).query("count >= 3")
    if not has_time:  # dates only -> hour analysis would be meaningless
        by_hour = by_hour.iloc[0:0]
    by_day = df.groupby("weekday")["engagement_rate"].mean()
    by_fmt = df.groupby("format")["engagement_rate"].agg(["mean", "count"])
    return {
        "by_hour": by_hour.sort_values("mean", ascending=False),
        "by_day": by_day.sort_values(ascending=False),
        "by_format": by_fmt.sort_values("mean", ascending=False),
    }
