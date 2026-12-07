"""NLP preprocessing: cleaning, hashtag/mention/emoji extraction, tokenization.

Two tokenizers are exposed:
- `simple_tokenize`: fast regex word tokenizer + stopword removal (used for keyword stats).
- `hf_tokenize`: Hugging Face subword tokenizer (WordPiece) to show how transformer models see text.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w*[^\W\d_]\w*)")  # needs a letter: skips "#2"
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF‍️]+",
    flags=re.UNICODE,
)
NON_ALNUM_RE = re.compile(r"[^a-z0-9₹\s]")
MULTISPACE_RE = re.compile(r"\s+")

STOPWORDS = set("""
a an the and or but if then so of to in on at by for with from up down out over under again further
is are was were be been being am do does did doing have has had having i me my myself we our ours you
your yours he him his she her it its they them their what which who whom this that these those here there
when where why how all any both each few more most other some such no nor not only own same than too very
can will just should now im ive its dont doesnt didnt cant wont also get got make made one two three
actually really every everything like need needed want first new full save tried ready use even way ways
""".split())


def extract_hashtags(text: str) -> list[str]:
    return [h.lower() for h in HASHTAG_RE.findall(text or "")]


def extract_emojis(text: str) -> list[str]:
    return EMOJI_RE.findall(text or "")


def clean_text(text: str, keep_hashtag_words: bool = False) -> str:
    """Lowercase, strip URLs/mentions/emojis/punctuation. Hashtags removed unless keep_hashtag_words."""
    t = (text or "").lower()
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = HASHTAG_RE.sub((lambda m: " " + m.group(1) + " ") if keep_hashtag_words else " ", t)
    t = EMOJI_RE.sub(" ", t)
    t = NON_ALNUM_RE.sub(" ", t)
    return MULTISPACE_RE.sub(" ", t).strip()


def simple_tokenize(text: str, remove_stopwords: bool = True, min_len: int = 2) -> list[str]:
    tokens = clean_text(text).split()
    return [
        tok for tok in tokens
        if len(tok) >= min_len and not tok.isdigit() and (not remove_stopwords or tok not in STOPWORDS)
    ]


@lru_cache(maxsize=1)
def _hf_tokenizer(name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)
    except Exception:
        return None


def hf_tokenize(text: str) -> dict:
    """Subword tokens + ids from a Hugging Face tokenizer (falls back gracefully if unavailable)."""
    tok = _hf_tokenizer()
    if tok is None:
        return {"available": False, "tokens": simple_tokenize(text, remove_stopwords=False), "ids": []}
    enc = tok(text, truncation=True, max_length=128)
    return {"available": True, "tokens": tok.convert_ids_to_tokens(enc["input_ids"]), "ids": enc["input_ids"]}


def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """Add cleaned text, tokens, hashtags and engagement metrics to the raw posts dataframe."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out["hashtags"] = out["caption"].apply(extract_hashtags)
    out["emojis"] = out["caption"].apply(extract_emojis)
    out["clean_caption"] = out["caption"].apply(clean_text)
    # hashtags are strong topic signals -> keep their words for embeddings/clustering
    out["topic_text"] = out["caption"].apply(lambda t: clean_text(t, keep_hashtag_words=True))
    out["tokens"] = out["caption"].apply(simple_tokenize)
    out["n_tokens"] = out["tokens"].apply(len)
    for col in ("likes", "comments", "saves", "shares", "reach"):
        if col not in out:
            out[col] = 0
    out["engagements"] = out["likes"] + out["comments"] + out["saves"] + out["shares"]
    out["engagement_rate"] = (out["engagements"] / out["reach"].clip(lower=1)).round(4)
    out["hour"] = out["timestamp"].dt.hour
    out["weekday"] = out["timestamp"].dt.day_name()
    out["week"] = out["timestamp"].dt.to_period("W").dt.start_time
    return out
