"""CLI for the cleaning stage: raw CSV in, clean CSV out, plus a report of every fix.

    python data/clean_data.py                                  # Kaggle raw file -> data/clean/instagram_reach_kaggle.csv
    python data/clean_data.py data/raw/messy_example.csv       # any messy export
    python data/clean_data.py in.csv out.csv

The app runs the same stage automatically on every dataset, so this is only needed to inspect or export.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cleaning import clean_bytes  # noqa: E402

src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "instagram_reach_kaggle.csv"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "clean" / src.name
res = clean_bytes(src.read_bytes())
for e in res.log:
    print(f"- {e['step']:<18} {e['detail']}" + (f"  [{e['rows']} rows]" if e["rows"] else ""))
out.parent.mkdir(parents=True, exist_ok=True)
res.df.to_csv(out, index=False)
print(f"wrote {out}")
