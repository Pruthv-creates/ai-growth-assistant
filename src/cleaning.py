"""Stage 0 of the pipeline: clean any Instagram posts CSV into the schema the rest of the app expects.

Real exports are inconsistent: different column names, broken encodings, "1.2k" likes, mixed date formats,
blank cells, duplicates, negative numbers. Every dataset (Kaggle, demo, uploads) goes through this stage,
and every fix is logged so the UI can show exactly what was changed.

Output schema: post_id, timestamp, format, caption, likes, comments, saves, shares, reach, followers,
top_comments (+ is_outlier flag).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TARGETS = ["post_id", "timestamp", "format", "caption", "likes", "comments", "saves", "shares", "reach",
           "followers", "top_comments"]
REQUIRED = ["caption", "likes"]  # everything else can be derived or defaulted
NUMERIC = ["likes", "comments", "saves", "shares", "reach", "followers"]

ALIASES: dict[str, list[str]] = {
    "post_id": ["post_id", "id", "postid", "shortcode", "media_id", "post"],
    "timestamp": ["timestamp", "date", "datetime", "time", "posted_at", "post_date", "created_at", "taken_at",
                  "upload_date", "published", "date_posted", "posted_on"],
    "format": ["format", "media_type", "type", "post_type", "content_type", "media"],
    "caption": ["caption", "text", "description", "content", "title", "post_text", "post_caption"],
    "likes": ["likes", "like_count", "likes_count", "num_likes", "no_of_likes", "total_likes"],
    "comments": ["comments", "comment_count", "comments_count", "num_comments", "no_of_comments"],
    "saves": ["saves", "saved", "save_count", "saves_count", "bookmarks"],
    "shares": ["shares", "share_count", "shares_count", "sends"],
    "reach": ["reach", "impressions", "views", "video_views", "plays", "view_count", "accounts_reached"],
    "followers": ["followers", "follower_count", "followers_count", "num_followers"],
    "top_comments": ["top_comments", "comments_text", "comment_text", "sample_comments"],
}
EXTRA_HASHTAGS = ["hashtags", "tags", "hashtag"]
NEW_FOLLOWS = ["follows", "new_followers", "followers_gained"]
FORMAT_MAP = {"video": "Reel", "reel": "Reel", "reels": "Reel", "clips": "Reel", "igtv": "Reel",
              "image": "Image", "photo": "Image", "picture": "Image", "static": "Image",
              "carousel": "Carousel", "carousel_album": "Carousel", "sidecar": "Carousel", "album": "Carousel"}
MISSING = {"", "nan", "none", "null", "n/a", "na", "-", "--", "?"}


@dataclass
class CleanResult:
    df: pd.DataFrame
    log: list[dict] = field(default_factory=list)  # {"step", "detail", "rows"}
    mapping: dict[str, str | None] = field(default_factory=dict)
    rows_in: int = 0
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)  # removed rows, as they were in the file

    @property
    def rows_out(self) -> int:
        return len(self.df)

    def has(self, step: str) -> bool:
        return any(e["step"] == step for e in self.log)


# --------------------------------------------------------------------------- helpers
def _key(name) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def read_csv_bytes(data: bytes) -> tuple[pd.DataFrame, str]:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc, dtype=str, keep_default_na=False), enc
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(data), encoding="latin-1", dtype=str, keep_default_na=False), "latin-1"


def guess_mapping(columns) -> dict[str, str | None]:
    """target column -> source column (or None)."""
    by_key = {_key(c): c for c in columns}
    mapping, used = {}, set()
    for target in TARGETS:
        mapping[target] = None
        for alias in ALIASES[target]:
            src = by_key.get(alias)
            if src is not None and src not in used:
                mapping[target] = src
                used.add(src)
                break
    return mapping


def _to_cp1252_bytes(s: str) -> bytes:
    out = bytearray()
    for ch in s:
        try:
            out += ch.encode("cp1252")
        except UnicodeEncodeError:
            if ord(ch) < 256:  # bytes cp1252 leaves undefined (0x81, 0x8d, ...) survive as C1 chars
                out.append(ord(ch))
            else:
                raise
    return bytes(out)


_MOJIBAKE_RUN = re.compile("[\x80-\xff\u0152-\u2122]+")


def _fix_run(m: re.Match) -> str:
    """A run of non-ASCII chars: if it is UTF-8 bytes shown as cp1252, decode it back; else keep it."""
    try:
        return _to_cp1252_bytes(m.group(0)).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return m.group(0)


def repair_text(s) -> str:
    """Fix mojibake (â€™ -> ’, ðŸ”¥ -> 🔥), non-breaking spaces, stray whitespace."""
    s = "" if s is None else str(s)
    if re.search("[ÃÂâð][\x80-\xbf\u0152-\u2122]", s):
        s = _MOJIBAKE_RUN.sub(_fix_run, s)
    s = s.replace("\xa0", " ").replace("\ufffd", "").replace("\r\n", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    return s.strip()


_NUM_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*([km](?![a-z]))?", re.I)


def parse_number(v) -> float:
    """'1,234' -> 1234, '1.2k' -> 1200, '3M' -> 3e6, '731 likes' -> 731, 'n/a' -> NaN."""
    s = str(v).strip().lower().replace(",", "").replace("_", "")
    if s in MISSING:
        return np.nan
    m = _NUM_RE.search(s)
    if not m:
        return np.nan
    return float(m.group(1)) * {"k": 1e3, "m": 1e6}.get((m.group(2) or "").lower(), 1)


def _detect_dayfirst(values: pd.Series) -> bool:
    """Look at a/b/yyyy dates: if some a > 12 it must be day-first; if some b > 12, month-first."""
    parts = values.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}").dropna().astype(int)
    if parts.empty:
        return False
    return bool((parts[0] > 12).any() and not (parts[1] > 12).any())


# --------------------------------------------------------------------------- the stage
def clean(raw: pd.DataFrame, mapping: dict[str, str | None] | None = None) -> CleanResult:
    res = CleanResult(df=pd.DataFrame(), rows_in=len(raw))
    log = res.log

    def note(step: str, detail: str, rows: int | None = None):
        log.append({"step": step, "detail": detail, "rows": rows})

    dropped: list[tuple[int, str]] = []  # (original row position, reason)

    def drop(mask: pd.Series, reason: str):
        dropped.extend((int(r), reason) for r in out.loc[mask, "_row"])

    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.astype(str).replace({"nan": "", "None": ""})

    # 1. map columns
    mapping = {**guess_mapping(raw.columns), **(mapping or {})}
    res.mapping = mapping
    renamed = {t: s for t, s in mapping.items() if s and _key(s) != t}
    if renamed:
        note("Map columns", ", ".join(f"{s} → {t}" for t, s in renamed.items()))
    missing = [c for c in REQUIRED if not mapping.get(c)]
    if missing:
        raise ValueError(f"Couldn't find a column for: {', '.join(missing)}. Pick it in the column mapping panel.")

    by_key = {_key(c): c for c in raw.columns}
    out = pd.DataFrame({t: raw[s] for t, s in mapping.items() if s})
    out["_row"] = np.arange(len(out))

    # 2. repair text (encoding, whitespace)
    text_cols = [c for c in ("caption", "top_comments", "format", "post_id") if c in out]
    changed = 0
    for c in text_cols:
        fixed = out[c].map(repair_text)
        changed += int((fixed != out[c]).sum())
        out[c] = fixed
    tag_col = next((by_key[a] for a in EXTRA_HASHTAGS if a in by_key and by_key[a] not in mapping.values()), None)
    if tag_col:
        tags = raw[tag_col].map(repair_text)
        out["caption"] = (out["caption"] + "\n" + tags).str.strip()
        note("Merge hashtags", f"Appended the `{tag_col}` column to captions so hashtags get analysed.")
    if changed:
        note("Repair text", "Fixed broken characters (e.g. â€™ → ’), non-breaking spaces and extra whitespace.", changed)

    # 3. numbers
    bad_total, neg_total, formatted = 0, 0, 0
    for c in NUMERIC:
        if c not in out:
            continue
        formatted += int(out[c].str.strip().str.contains(r"^-?[\d.]+\s*[kKmM]$|\d,\d|\d\s*[a-zA-Z]{2,}", regex=True).sum())
        vals = out[c].map(parse_number)
        bad_total += int((vals.isna() & ~out[c].str.strip().str.lower().isin(MISSING)).sum())
        blanks = int(vals.isna().sum())
        neg = int((vals < 0).sum())
        neg_total += neg
        out[c] = vals.clip(lower=0)
        if blanks:
            out[c] = out[c].fillna(out[c].median() if c in ("reach", "followers") else 0)
            note("Fill blanks", f"{blanks} blank/unreadable `{c}` values → "
                 f"{'median' if c in ('reach', 'followers') else '0'}.", blanks)
        out[c] = out[c].round().astype(int)
    if formatted:
        note("Parse numbers", "Converted values like '1,234', '1.2k' and '731 likes' to plain numbers.", formatted)
    if bad_total:
        note("Parse numbers", "Values that weren't numbers at all (e.g. 'lots').", bad_total)
    if neg_total:
        note("Clip negatives", "Negative counts set to 0.", neg_total)
    for c in ("comments", "saves", "shares"):
        if c not in out:
            out[c] = 0
            note("Default column", f"No `{c}` column, so it's 0 for every post.")

    # 4. dates
    if "timestamp" in out:
        raw_ts = out["timestamp"].str.strip()
        dayfirst = _detect_dayfirst(raw_ts)
        ts = pd.to_datetime(raw_ts, errors="coerce", format="mixed")
        numeric_dmy = raw_ts.str.match(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}")
        if dayfirst and numeric_dmy.any():  # only re-read the a/b/yyyy ones; ISO dates stay as they are
            ts[numeric_dmy] = pd.to_datetime(raw_ts[numeric_dmy], errors="coerce", format="mixed", dayfirst=True)
        if dayfirst:
            note("Parse dates", "Numeric dates like 05/06 read as day/month (a day above 12 appeared first).")
        bad = int(ts.isna().sum())
        mixed = out["timestamp"].str.replace(r"\d+", "0", regex=True).str.replace(r"[A-Za-z]+", "a", regex=True).nunique()
        if mixed > 1:
            note("Parse dates", f"Read {mixed} different date formats into one.")
        out["timestamp"] = ts
        if bad:
            drop(ts.isna(), "Missing or unreadable date")
            out = out[ts.notna()]
            note("Drop rows", "Rows with a missing or unreadable date.", bad)
    else:
        out["timestamp"] = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(out), freq="D")
        note("Default column", "No date column, so posts got one synthetic day each in file order. "
             "Trends are only indicative.")
    out = out.sort_values(["timestamp", "_row"]).reset_index(drop=True)
    if (out["timestamp"].dt.hour == 0).all() and (out["timestamp"].dt.minute == 0).all():
        note("Note", "Dates have no time of day, so best-hour analysis is skipped (weekday is used instead).")

    # 5. followers
    if "followers" not in out:
        follows = next((by_key[a] for a in NEW_FOLLOWS if a in by_key), None)
        if follows:
            gained = raw[follows].map(parse_number).fillna(0).clip(lower=0).to_numpy()[out["_row"].to_numpy()]
            out["followers"] = np.cumsum(gained).astype(int)
            note("Derive column", f"followers = running total of `{follows}` (new followers per post).")
        else:
            out["followers"] = 0

    # 6. reach (engagement-rate denominator)
    if "reach" not in out:
        if (out["followers"] > 0).any():
            out["reach"] = out["followers"].clip(lower=1)
            note("Derive column", "No reach/impressions column, so engagement rate uses followers.")
        else:
            raise ValueError("Need a reach, impressions, views or followers column to compute engagement rate.")

    # 7. categories
    if "format" in out:
        before = out["format"].copy()
        out["format"] = out["format"].map(lambda v: FORMAT_MAP.get(_key(v), v.strip().title() if v.strip() else "Post"))
        n = int((before != out["format"]).sum())
        if n:
            note("Standardise labels", "Formats unified (e.g. 'VIDEO', 'reel ' → 'Reel').", n)
    else:
        out["format"] = "Post"
        note("Default column", "No format column, so every post is labelled 'Post'.")
    if "top_comments" not in out:
        out["top_comments"] = ""
        note("Default column", "No comment text, so sentiment analysis is skipped.")

    # 8. invalid rows
    empty = out["caption"].str.len() == 0
    if empty.any():
        note("Drop rows", "Rows with an empty caption.", int(empty.sum()))
        drop(empty, "Empty caption")
        out = out[~empty]
    zero = out["reach"] <= 0
    if zero.any():
        note("Drop rows", "Rows with zero reach (engagement rate undefined).", int(zero.sum()))
        drop(zero, "Zero reach (engagement rate undefined)")
        out = out[~zero]
    impossible = out[["likes", "comments", "saves", "shares"]].sum(axis=1) > out["reach"] * 5
    if impossible.any():
        note("Flag", "Posts with engagements far above reach (likely a data error) are flagged as outliers.",
             int(impossible.sum()))

    # 9. duplicates
    if "post_id" in out:
        dup = out["post_id"].duplicated(keep="last") & (out["post_id"] != "")
    else:
        dup = pd.Series(False, index=out.index)
    dup |= out.duplicated(subset=["timestamp", "caption"], keep="last")
    if dup.any():
        note("Remove duplicates", "Same post appearing more than once (kept the latest copy).", int(dup.sum()))
        drop(dup, "Duplicate post (a later copy was kept)")
        out = out[~dup]
    out = out.reset_index(drop=True)

    # 10. ids
    if "post_id" not in out or (out["post_id"] == "").any():
        out["post_id"] = [f"P{i + 1:03d}" for i in range(len(out))]
        note("Default column", "Generated post IDs.")

    # 11. outliers (flag, don't delete: viral posts are real)
    er = out[["likes", "comments", "saves", "shares"]].sum(axis=1) / out["reach"].clip(lower=1)
    q1, q3 = er.quantile([0.25, 0.75])
    out["is_outlier"] = (er > q3 + 3 * (q3 - q1)) | (er < q1 - 3 * (q3 - q1)) | (er > 5)
    if out["is_outlier"].any():
        note("Flag outliers", "Unusual engagement rates are flagged (kept in the data).", int(out["is_outlier"].sum()))

    if len(out) < 10:
        raise ValueError(f"Only {len(out)} usable posts after cleaning; need at least 10.")
    res.df = out[TARGETS + ["is_outlier"]]
    if dropped:
        rows, reasons = zip(*dropped)
        d = raw.iloc[list(rows)].copy()
        d.insert(0, "reason", reasons)
        d.insert(0, "csv_line", [r + 2 for r in rows])  # +1 for the header, +1 to count from 1
        res.dropped = d.sort_values("csv_line").reset_index(drop=True)
    note("Done", f"{res.rows_in} rows in → {len(out)} clean posts.", len(out))
    return res


def clean_bytes(data: bytes, mapping: dict[str, str | None] | None = None) -> CleanResult:
    raw, enc = read_csv_bytes(data)
    res = clean(raw, mapping)
    if enc != "utf-8":
        res.log.insert(0, {"step": "Read file", "detail": f"File wasn't UTF-8; read it as {enc}.", "rows": None})
    return res
