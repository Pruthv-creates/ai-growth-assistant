"""LLM-powered content recommendations, grounded in trend + performance data.

The LLM gets a compact data brief (rising/declining topics, best format, best times, top hashtags,
best posts) and must return JSON ideas that each reference the data point they're based on.
Ideas are validated (schema + hashtags must exist in the account's data or be marked new) and
scored for relevance against the rising topic clusters. Rule-based fallback if no LLM.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .rag import pct

REC_SYSTEM = """You are a content strategist for an Instagram creator. Using ONLY the DATA BRIEF,
propose post ideas that will grow engagement. Respond in JSON:
{"ideas": [{"title": str, "format": "Reel"|"Carousel"|"Image", "hook": str, "caption": str,
"hashtags": [str], "post_time": str, "why": str}]}
"why" must reference a specific number or finding from the brief. Do not invent statistics."""


def data_brief(df: pd.DataFrame, trends: pd.DataFrame, hashtags: pd.DataFrame, times: dict) -> str:
    rising = trends[trends["status"].str.contains("Rising")]
    stable = trends[trends["status"].str.contains("Stable")]
    declining = trends[trends["status"].str.contains("Declining")]
    best_posts = df.sort_values("engagement_rate", ascending=False).head(5)
    lines = [
        f"Account average engagement rate: {pct(df['engagement_rate'].mean())}",
        "Rising topics: " + "; ".join(f"{r.topic} ({r.recent_vs_earlier}, recent ER {pct(r.recent_er or 0)})" for r in rising.itertuples()),
        "Stable topics: " + "; ".join(f"{r.topic} (ER {pct(r.avg_engagement_rate)})" for r in stable.itertuples()),
        "Declining topics: " + "; ".join(f"{r.topic} ({r.recent_vs_earlier})" for r in declining.itertuples()),
        "Format ER: " + ", ".join(f"{f} {pct(r['mean'])}" for f, r in times["by_format"].iterrows()),
        "Best hours: " + (", ".join(f"{h:02d}:00 ({pct(r['mean'])})" for h, r in times["by_hour"].head(3).iterrows())
                          or f"not available; best weekday {times['by_day'].index[0]}"),
        "Top hashtags by lift: " + ", ".join(f"{r.hashtag} {r.lift_vs_account}x" for r in hashtags.head(10).itertuples()),
        "Best posts: " + " | ".join(f"\"{p.caption.splitlines()[0]}\" ({p.format}, {pct(p.engagement_rate)})" for p in best_posts.itertuples()),
    ]
    return "\n".join(lines)


def _fallback_ideas(trends: pd.DataFrame, hashtags: pd.DataFrame, times: dict, n: int) -> list[dict]:
    best_fmt = times["by_format"].index[0]
    best_time = (f"{times['by_hour'].index[0]:02d}:00" if len(times["by_hour"]) else times["by_day"].index[0])
    ideas = []
    ranked = pd.concat([trends[trends["status"].str.contains("Rising")],
                        trends[trends["status"].str.contains("Stable")]])
    for r in ranked.head(n).itertuples():
        tags = [t.strip() for t in r.top_hashtags.split(",") if t.strip()]
        ideas.append({
            "title": f"Double down on: {r.topic}",
            "format": best_fmt,
            "hook": f"The {r.topic.split(' · ')[0]} content you keep saving — part 2",
            "caption": f"New {r.topic.split(' · ')[0]} post. Save this for later!",
            "hashtags": tags,
            "post_time": best_time,
            "why": f"Topic is {r.status.split(' ', 1)[-1].lower()} ({r.recent_vs_earlier} recent vs earlier ER); "
                   f"{best_fmt} is your best format.",
        })
    return ideas


def generate_ideas(df, trends, hashtags, times, llm=None, n: int = 5, extra: str = "") -> tuple[list[dict], str]:
    brief = data_brief(df, trends, hashtags, times)
    if llm is None or not llm.available:
        return _fallback_ideas(trends, hashtags, times, n), "rule-based (no LLM key)"
    raw = llm.chat(REC_SYSTEM, f"DATA BRIEF:\n{brief}\n\nGive {n} ideas. {extra}", temperature=0.6,
                   max_tokens=1500, json_mode=True)
    try:
        ideas = json.loads(raw)["ideas"]
        assert isinstance(ideas, list) and ideas
        clean = []
        for it in ideas[:n]:
            if not all(k in it for k in ("title", "format", "hashtags", "why")):
                continue
            it["hashtags"] = [h if h.startswith("#") else f"#{h}" for h in it.get("hashtags", [])]
            clean.append(it)
        return (clean or _fallback_ideas(trends, hashtags, times, n)), f"LLM ({llm.model})"
    except Exception:
        return _fallback_ideas(trends, hashtags, times, n), "rule-based (LLM output invalid JSON)"


def evaluate_ideas(ideas: list[dict], embedder, centroids_by_status: dict, known_hashtags: set[str],
                   brief: str) -> pd.DataFrame:
    """Score each idea: relevance to rising topics, hashtag validity, and whether its
    justification uses numbers that actually exist in the data brief."""
    rows = []
    rising = centroids_by_status.get("rising")
    declining = centroids_by_status.get("declining")
    brief_nums = set(re.findall(r"\d+(?:\.\d+)?", brief))
    for it in ideas:
        text = f"{it.get('title', '')}. {it.get('hook', '')}. {it.get('caption', '')}"
        v = embedder.encode([text])[0]
        rel_rising = float(np.max(rising @ v)) if rising is not None and len(rising) else None
        rel_declining = float(np.max(declining @ v)) if declining is not None and len(declining) else None
        tags = it.get("hashtags", [])
        known = [t for t in tags if t.lower() in known_hashtags]
        why_nums = set(re.findall(r"\d+(?:\.\d+)?", it.get("why", "")))
        rows.append({
            "idea": it.get("title", ""),
            "rising_topic_similarity": round(rel_rising, 3) if rel_rising is not None else None,
            "declining_topic_similarity": round(rel_declining, 3) if rel_declining is not None else None,
            "hashtags_from_data": f"{len(known)}/{len(tags)}",
            "why_cites_real_numbers": bool(why_nums) and why_nums <= brief_nums,
        })
    return pd.DataFrame(rows)
