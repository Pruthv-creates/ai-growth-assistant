"""Build data/raw/messy_example.csv: the demo posts, deliberately broken the way real exports are.

Renamed columns, '1.2k' / '1,234' numbers, mixed date formats, broken encoding (â€™), blanks, 'n/a',
negative values, duplicates, inconsistent format labels, empty captions. Used to test the cleaning stage.

    python data/make_messy_example.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "posts.csv")
rng = np.random.default_rng(7)
ts = pd.to_datetime(df["timestamp"])

df = df.rename(columns={"post_id": "Post ID", "timestamp": "Posted On", "format": "Media Type", "caption": "Caption",
                        "likes": "Likes", "comments": "Comment Count", "saves": "Saved", "shares": "Shares",
                        "reach": "Impressions", "followers": "Followers", "top_comments": "Top Comments"})
df = df.astype(object)
fmts = ["%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%b %d, %Y %I:%M %p", "%Y-%m-%dT%H:%M:%S"]
df["Posted On"] = [t.strftime(fmts[i % 4]) for i, t in enumerate(ts)]
df["Media Type"] = df["Media Type"].map(lambda f: rng.choice({"Reel": ["Reel", "VIDEO", "reels ", "clips"],
                                                              "Carousel": ["Carousel", "CAROUSEL_ALBUM", "sidecar"],
                                                              "Image": ["Image", "IMAGE", "photo"]}[f]))
for i in rng.choice(len(df), 25, replace=False):
    v = int(df.at[i, "Likes"])
    df.at[i, "Likes"] = f"{v / 1000:.1f}k" if v >= 1000 else f"{v:,} likes"
for i in rng.choice(len(df), 20, replace=False):
    df.at[i, "Impressions"] = f"{int(df.at[i, 'Impressions']):,}"
for i in rng.choice(len(df), 8, replace=False):
    df.at[i, "Saved"] = rng.choice(["", "n/a", "-", "?"])
for i in rng.choice(len(df), 3, replace=False):
    df.at[i, "Shares"] = -int(df.at[i, "Shares"])
for i in rng.choice(len(df), 12, replace=False):  # UTF-8 text read as cp1252 somewhere upstream (like Excel)
    b = str(df.at[i, "Caption"]).replace("'", "’").encode("utf-8")
    df.at[i, "Caption"] = "".join(bytes([x]).decode("cp1252", "ignore") or chr(x) for x in b) + "\xa0\xa0"
df.at[5, "Caption"] = "   "
df.at[9, "Posted On"] = "not a date"
df.at[12, "Impressions"] = "0"
df = pd.concat([df, df.iloc[[20, 40, 60]]], ignore_index=True)  # duplicates
out = ROOT / "raw" / "messy_example.csv"
df.to_csv(out, index=False)
print(f"wrote {out} ({len(df)} rows)")
