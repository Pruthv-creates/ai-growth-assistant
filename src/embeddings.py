"""Text embeddings + vector store.

Embedder: Sentence Transformers (all-MiniLM-L6-v2). If the model can't be loaded (offline, no torch),
falls back to TF-IDF + SVD (LSA) so the whole app still runs.

VectorStore: FAISS inner-product index over L2-normalised vectors (= cosine similarity),
with a NumPy fallback.
"""
from __future__ import annotations

import os

import numpy as np

ST_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class Embedder:
    def __init__(self, corpus_for_fallback: list[str] | None = None, use_lsa: bool = True):
        self.use_lsa = use_lsa
        self.mode = "fallback"
        self.model = None
        if os.getenv("FORCE_TFIDF") != "1":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(ST_MODEL)
                self.mode = "sentence-transformers"
            except Exception:
                self.model = None
        if self.model is None:
            self._fit_fallback(corpus_for_fallback or ["placeholder text"])

    # ---- fallback: TF-IDF + LSA ----
    def _fit_fallback(self, corpus: list[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        X = self.tfidf.fit_transform(corpus)
        if self.use_lsa:  # dense low-rank space: better for clustering
            n_comp = max(2, min(100, X.shape[1] - 1, X.shape[0] - 1))
            self.svd = TruncatedSVD(n_components=n_comp, random_state=0).fit(X)
            self.mode = "tfidf-lsa (fallback)"
        else:  # raw sparse tf-idf: better for lexical retrieval
            self.svd = None
            self.mode = "tfidf (fallback)"

    def refit_fallback(self, corpus: list[str]):
        if self.model is None:
            self._fit_fallback(corpus)

    def encode(self, texts: list[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if self.model is not None:
            return _normalize(self.model.encode(texts, batch_size=64, show_progress_bar=False))
        X = self.tfidf.transform(texts)
        out = self.svd.transform(X) if self.svd is not None else X.toarray()
        out[X.getnnz(axis=1) == 0] = 0.0  # unknown vocabulary -> zero vector, not a random direction
        return _normalize(out)

    @property
    def is_semantic(self) -> bool:
        return self.model is not None


class VectorStore:
    """Cosine-similarity vector index (FAISS if installed)."""

    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype="float32")
        self.payloads: list[dict] = []
        try:
            import faiss
            self.index = faiss.IndexFlatIP(dim)
            self.backend = "faiss"
        except Exception:
            self.index = None
            self.backend = "numpy"

    def add(self, vectors: np.ndarray, payloads: list[dict]):
        vectors = _normalize(vectors)
        if self.index is not None:
            self.index.add(vectors)
        self.vectors = np.vstack([self.vectors, vectors])
        self.payloads.extend(payloads)

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[dict, float]]:
        q = _normalize(query_vec.reshape(1, -1))
        k = min(k, len(self.payloads))
        if k == 0:
            return []
        if self.index is not None:
            scores, idx = self.index.search(q, k)
            pairs = zip(idx[0], scores[0])
        else:
            sims = self.vectors @ q[0]
            top = np.argsort(-sims)[:k]
            pairs = zip(top, sims[top])
        return [(self.payloads[i], float(s)) for i, s in pairs if i >= 0]

    def __len__(self):
        return len(self.payloads)
