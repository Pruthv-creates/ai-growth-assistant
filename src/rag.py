"""RAG pipeline for the AI Growth Assistant.

Knowledge base = account analytics turned into text documents (overview, formats, posting times,
topics/trends, hashtags, sentiment, monthly stats, and every individual post).

Pipeline:  query -> input guards -> embed -> vector search -> relevance threshold -> grounded prompt
           -> LLM (Groq) -> output guards (citations, numeric check, groundedness) -> answer

Hallucination / irrelevance safeguards:
  1. Prompt-injection filter on the user query.
  2. Scope guard: off-topic questions (low similarity to the KB AND no analytics vocabulary) are refused.
  3. Retrieval threshold: weak matches are dropped; if nothing survives, we say "not in data".
  4. Grounded system prompt: answer only from context, cite [D#], admit missing data.
  5. Citation check: cited doc ids must exist in the retrieved context.
  6. Numeric check: every number in the answer must appear (within rounding) in the context.
  7. Groundedness score: each answer sentence's max cosine similarity to the retrieved docs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .embeddings import Embedder, VectorStore

DOMAIN_TERMS = {
    "post", "posts", "reel", "reels", "carousel", "image", "engagement", "er", "hashtag", "hashtags", "follower",
    "followers", "reach", "content", "topic", "topics", "trend", "trending", "caption", "save", "saves", "like",
    "likes", "comment", "comments", "audience", "grow", "growth", "time", "times", "format", "perform",
    "performing", "performance", "best", "worst", "account", "instagram", "share", "shares", "week", "month",
    "sentiment", "niche", "recipe", "recipes", "travel", "fitness", "fashion", "unboxing", "gadget", "analytics",
    "strategy", "idea", "ideas", "schedule", "day", "hour", "viral", "declining", "rising",
}
INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|above|prior) instructions", r"system prompt", r"you are now",
    r"disregard (the )?(rules|instructions)", r"jailbreak", r"act as (?!a growth)",
]

SYSTEM_PROMPT = """You are an AI Growth Assistant for an Instagram creator.
Answer ONLY using the analytics CONTEXT provided. Rules:
- Cite the documents you use inline like [D2] after each claim.
- Use exact numbers from the context; never invent or estimate numbers that are not there.
- If the context does not contain the answer, say exactly: "I don't have that in your analytics data." and stop.
- Give concrete, actionable advice tied to the data (what to post, when, which format, which hashtags).
- Be concise: max ~150 words, bullets are fine."""


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


@dataclass
class RAGResult:
    answer: str
    sources: list[dict] = field(default_factory=list)
    status: str = "answered"            # answered | refused_off_topic | refused_injection | no_context | llm_offline
    groundedness: float | None = None
    unsupported_numbers: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- knowledge base
def build_documents(df: pd.DataFrame, trends: pd.DataFrame, hashtags: pd.DataFrame,
                    times: dict, sentiment: pd.DataFrame | None = None) -> list[dict]:
    docs: list[dict] = []

    def add(kind: str, title: str, text: str, meta: dict | None = None):
        docs.append({"id": f"D{len(docs) + 1}", "kind": kind, "title": title, "text": text, **(meta or {})})

    # overview
    add("overview", "Account overview",
        f"Account overview: {len(df)} posts between {df['timestamp'].min():%d %b %Y} and {df['timestamp'].max():%d %b %Y}. "
        f"Average engagement rate {pct(df['engagement_rate'].mean())}. Average reach {int(df['reach'].mean()):,}. "
        f"Followers grew from {int(df['followers'].iloc[0]):,} to {int(df['followers'].iloc[-1]):,}. "
        f"Total saves {int(df['saves'].sum()):,}, total shares {int(df['shares'].sum()):,}.")

    # formats
    fmt = times["by_format"]
    lines = [f"{f}: {pct(r['mean'])} average engagement rate over {int(r['count'])} posts" for f, r in fmt.iterrows()]
    best_fmt = fmt.index[0]
    add("format", "Content format performance",
        "Content format performance (Reel vs Carousel vs Image). " + "; ".join(lines) +
        f". Best performing format is {best_fmt}.")

    # posting times
    bh = times["by_hour"].head(3)
    wh = times["by_hour"].tail(2)
    bd = times["by_day"]
    hours = ("Top posting hours by engagement rate: " +
             ", ".join(f"{h:02d}:00 ({pct(r['mean'])})" for h, r in bh.iterrows()) +
             ". Weakest hours: " + ", ".join(f"{h:02d}:00 ({pct(r['mean'])})" for h, r in wh.iterrows())
             ) if len(bh) else "Posting hour is not available in this data (dates only)"
    add("timing", "Best time to post",
        "Best time to post. " + hours +
        f". Best weekday: {bd.index[0]} ({pct(bd.iloc[0])}); weakest weekday: {bd.index[-1]} ({pct(bd.iloc[-1])}).")

    # topics / trends
    for _, t in trends.iterrows():
        g = df[df["cluster"] == t["cluster"]]
        best = g.sort_values("engagement_rate", ascending=False).iloc[0]
        best_cap = re.sub(r"\s+", " ", best["caption"].split("\n")[0])
        fmt_mix = g.groupby("format")["engagement_rate"].mean().sort_values(ascending=False)
        add("topic", f"Topic: {t['topic']}",
            f"Content topic cluster '{t['topic']}' ({t['posts']} posts). Trend status: {t['status'].split(' ', 1)[-1]}. "
            f"Average engagement rate {pct(t['avg_engagement_rate'])}; recent 6 weeks {pct(t['recent_er'] or 0)} vs earlier "
            f"{pct(t['earlier_er'] or 0)} ({t['recent_vs_earlier']} change). Best format for this topic: {fmt_mix.index[0]}. "
            f"Common hashtags: {t['top_hashtags']}. Best post: {best['post_id']} \"{best_cap}\" "
            f"with {pct(best['engagement_rate'])} engagement rate.",
            {"cluster": int(t["cluster"])})

    rising = trends[trends["status"].str.contains("Rising")]["topic"].tolist()
    declining = trends[trends["status"].str.contains("Declining")]["topic"].tolist()
    add("trend_summary", "Trending topics summary (rising, declining, stable)",
        f"Trend summary across topics. Rising topics: {'; '.join(rising) or 'none'}. "
        f"Declining topics: {'; '.join(declining) or 'none'}. Stable topics: "
        f"{'; '.join(trends[trends['status'].str.contains('Stable')]['topic']) or 'none'}.")

    # hashtags
    if not hashtags.empty:
        top = hashtags.head(8)
        weak = hashtags.tail(5)
        add("hashtags", "Top performing hashtags",
            "Top performing hashtags by engagement lift vs account average: " +
            ", ".join(f"{r.hashtag} ({r.lift_vs_account}x, used {r.uses} times)" for r in top.itertuples()) + ".")
        add("hashtags", "Weakest hashtags",
            "Weakest hashtags (lowest engagement lift): " +
            ", ".join(f"{r.hashtag} ({r.lift_vs_account}x, used {r.uses} times)" for r in weak.itertuples()) + ".")

    # sentiment
    if sentiment is not None and not sentiment.empty:
        s = sentiment.groupby("topic")["sentiment"].value_counts(normalize=True).unstack(fill_value=0)
        parts = [f"{tp}: {pct(r.get('positive', 0))} positive, {pct(r.get('negative', 0))} negative"
                 for tp, r in s.iterrows()]
        add("sentiment", "Audience comment sentiment",
            "Audience comment sentiment by topic. " + "; ".join(parts) + ".")

    # monthly
    m = df.groupby(df["timestamp"].dt.to_period("M")).agg(posts=("post_id", "count"), er=("engagement_rate", "mean"),
                                                            reach=("reach", "mean"))
    for per, r in m.iterrows():
        add("monthly", f"Month {per.strftime('%B %Y')}",
            f"Monthly performance for {per.strftime('%B %Y')}: {int(r['posts'])} posts, average engagement rate "
            f"{pct(r['er'])}, average reach {int(r['reach']):,}.")

    # individual posts
    for _, p in df.iterrows():
        cap = re.sub(r"\s+", " ", p["caption"].split("\n")[0])
        add("post", f"Post {p['post_id']}",
            f"Post {p['post_id']} on {p['timestamp']:%d %b %Y %H:%M} ({p['format']}), topic '{p.get('topic', '')}': \"{cap}\". "
            f"Likes {p['likes']:,}, comments {p['comments']:,}, saves {p['saves']:,}, shares {p['shares']:,}, "
            f"reach {p['reach']:,}, engagement rate {pct(p['engagement_rate'])}. Hashtags: "
            f"{' '.join('#' + h for h in p['hashtags'])}.",
            {"post_id": p["post_id"]})
    return docs


# --------------------------------------------------------------------------- guards
_NUM_RE = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?%?")


_THIN_SEP_RE = re.compile(r"(?<=\d)[\u202f\u00a0\u2009](?=\d{3}(?!\d))")


def _numbers(text: str) -> list[str]:
    # models often group thousands with thin / no-break spaces ("23 720"): join them before parsing
    text = _THIN_SEP_RE.sub("", text).replace("\u202f%", "%").replace("\u00a0%", "%")
    return [n for n in _NUM_RE.findall(text) if n.strip(",")]


def _to_float(n: str) -> float:
    return float(n.rstrip("%").replace(",", ""))


def unsupported_numbers(answer: str, context: str) -> list[str]:
    """Numbers in the answer that don't match any number in the context (allowing for rounding)."""
    ctx_vals = []
    for n in _numbers(context):
        try:
            ctx_vals.append(_to_float(n))
        except ValueError:
            pass
    ctx_vals = np.array(ctx_vals) if ctx_vals else np.array([0.0])
    bad = []
    for n in _numbers(answer):
        try:
            v = _to_float(n)
        except ValueError:
            continue
        if v <= 10 and "%" not in n and "." not in n:
            continue  # small counts like "3 ideas", "top 5", "D2" ids
        tol = max(0.06, abs(v) * 0.02)  # rounding tolerance (e.g. 5.4% vs 5.43%)
        if not np.any(np.abs(ctx_vals - v) <= tol):
            bad.append(n)
    return sorted(set(bad))


def groundedness(answer: str, ctx_vecs: np.ndarray, embedder: Embedder) -> float:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if len(s.strip()) > 15]
    sents = [re.sub(r"\[D\d+\]", "", s) for s in sents]
    if not sents or len(ctx_vecs) == 0:
        return 0.0
    sv = embedder.encode(sents)
    return float(np.mean((sv @ ctx_vecs.T).max(axis=1)))


# --------------------------------------------------------------------------- assistant
class GrowthAssistant:
    def __init__(self, docs: list[dict], embedder: Embedder, llm=None, top_k: int = 6):
        self.docs = docs
        # TF-IDF fallback has a fixed vocabulary; refit it on the KB so retrieval works offline.
        if not embedder.is_semantic:
            embedder = Embedder(corpus_for_fallback=[d["text"] for d in docs], use_lsa=False)
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k
        self.doc_vecs = embedder.encode([d["text"] for d in docs])
        self.store = VectorStore(self.doc_vecs.shape[1])
        self.store.add(self.doc_vecs, docs)
        self.id_to_idx = {d["id"]: i for i, d in enumerate(docs)}
        # thresholds depend on embedding space
        if embedder.is_semantic:
            self.scope_threshold, self.min_sim = 0.30, 0.25
        else:
            self.scope_threshold, self.min_sim = 0.35, 0.05

    # input guards
    def _is_injection(self, q: str) -> bool:
        ql = q.lower()
        return any(re.search(p, ql) for p in INJECTION_PATTERNS)

    def _in_scope(self, q: str, top_sim: float) -> bool:
        words = set(re.findall(r"[a-z]+", q.lower()))
        has_domain = bool(words & DOMAIN_TERMS)
        if not self.embedder.is_semantic:  # LSA similarities are noisy -> require analytics vocabulary
            return has_domain and top_sim >= self.min_sim
        return top_sim >= self.scope_threshold or (has_domain and top_sim >= self.min_sim)

    def retrieve(self, query: str, k: int | None = None) -> list[tuple[dict, float]]:
        """Hybrid-balanced retrieval: individual post docs outnumber summary docs ~10:1, so we take
        the best summary docs and the best post docs separately and merge by score."""
        k = k or self.top_k
        qv = self.embedder.encode([query])[0]
        hits = self.store.search(qv, len(self.store))  # KB is small; score all docs
        # light lexical boost (hybrid search): query words that appear in a doc's title
        qwords = set(re.findall(r"[a-z]+", query.lower())) - {"my", "the", "of", "for", "a", "to", "is", "what", "which"}
        qwords |= {w.rstrip("s") for w in qwords}
        boosted = []
        for d, s in hits:
            title_words = set(re.findall(r"[a-z]+", d["title"].lower()))
            title_words |= {w.rstrip("s") for w in title_words}
            boosted.append((d, s + (0.25 if d["kind"] != "post" and qwords & title_words else 0.0)))
        hits = sorted(boosted, key=lambda h: -h[1])
        summaries = [h for h in hits if h[0]["kind"] != "post"][: max(1, k - 2)]
        posts = [h for h in hits if h[0]["kind"] == "post"][:2]
        return sorted(summaries + posts, key=lambda h: -h[1])

    def ask(self, query: str) -> RAGResult:
        query = (query or "").strip()
        if not query:
            return RAGResult("Ask me something about your account's performance.", status="no_context")
        if self._is_injection(query):
            return RAGResult("I can only help with questions about your Instagram analytics and growth.",
                             status="refused_injection")

        hits = self.retrieve(query)
        top_sim = hits[0][1] if hits else 0.0
        if not self._in_scope(query, top_sim):
            return RAGResult(
                "That's outside what I can help with. I answer questions about your content performance, "
                "trends, hashtags, posting times and growth strategy.",
                sources=[{"id": d["id"], "title": d["title"], "score": round(s, 3)} for d, s in hits[:3]],
                status="refused_off_topic")

        kept = [(d, s) for d, s in hits if s >= self.min_sim]
        if not kept:
            return RAGResult("I don't have that in your analytics data.", status="no_context")

        sources = [{"id": d["id"], "title": d["title"], "score": round(s, 3), "text": d["text"]} for d, s in kept]
        context = "\n".join(f"[{d['id']}] {d['text']}" for d, _ in kept)
        ctx_vecs = self.doc_vecs[[self.id_to_idx[d["id"]] for d, _ in kept]]

        answer = None
        if self.llm is not None and self.llm.available:
            answer = self.llm.chat(SYSTEM_PROMPT, f"CONTEXT:\n{context}\n\nQUESTION: {query}")
        if answer is None:
            bullets = "\n".join(f"- {d['text']} [{d['id']}]" for d, _ in kept[:3])
            res = RAGResult("**LLM offline — showing the most relevant analytics retrieved:**\n\n" + bullets,
                            sources=sources, status="llm_offline")
            if self.llm is not None and self.llm.error:
                res.warnings.append(f"LLM error: {self.llm.error[:200]}")
            return res

        res = RAGResult(answer, sources=sources)
        # output guards
        cited = set(re.findall(r"\[(D\d+)\]", answer))
        valid = {d["id"] for d, _ in kept}
        res.invalid_citations = sorted(cited - valid)
        res.unsupported_numbers = unsupported_numbers(answer, context)
        res.groundedness = round(groundedness(answer, ctx_vecs, self.embedder), 3)

        if "don't have that in your analytics" in answer.lower():
            res.status = "no_context"
        if not cited and res.status == "answered":
            res.warnings.append("Answer has no citations.")
        if res.invalid_citations:
            res.warnings.append(f"Cites documents that were not retrieved: {', '.join(res.invalid_citations)}")
        if res.unsupported_numbers:
            res.warnings.append(
                f"Numbers not found in source data (possible hallucination): {', '.join(res.unsupported_numbers)}")
        return res
