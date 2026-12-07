"""CLI: build the pipeline, run the RAG eval set, print a report. Also pre-downloads all models.

    python run_eval.py                       # demo dataset (the eval questions are written for it)
    python run_eval.py data/raw/xyz.csv      # any CSV; it is cleaned first
"""
import sys

from dotenv import load_dotenv

from src import pipeline, sentiment
from src.evaluate import run_eval
from src.llm import LLM

load_dotenv()
b = pipeline.build_from_bytes(open(sys.argv[1] if len(sys.argv) > 1 else "data/posts.csv", "rb").read())
print("Cleaning:", "; ".join(e["detail"] for e in b.cleaning.log))
llm = LLM()
a = pipeline.make_assistant(b, llm=llm)
print(f"Embeddings: {b.embedder.mode} | Sentiment: {sentiment.model_name()} | "
      f"Vector store: {a.store.backend} | LLM: {llm.model if llm.available else 'offline'}")
print(f"Topics found (k={b.cluster_info['k']}):")
print(b.trends[["topic", "posts", "avg_engagement_rate", "recent_vs_earlier", "status"]].to_string(index=False))
df, summary = run_eval(a)
print("\nEval:")
print(df[["question", "status", "guard_correct", "retrieval_hit", "groundedness", "unsupported_numbers"]].to_string(index=False))
print("\nSummary:", summary)
