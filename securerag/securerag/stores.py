"""Vector stores. Both support PRE-filtering by access group (filter before ranking)."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Chunk:
    doc_id: str
    group: str
    text: str


def chunk_docs(docs, max_words=120):
    out = []
    for d in docs:
        words = d.text.split()
        for i in range(0, len(words), max_words):
            out.append(Chunk(d.id, d.group, " ".join(words[i:i + max_words])))
    return out


class TfidfStore:
    """Offline lexical retriever (used for CI and for the baseline when no embedding model is available)."""
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)

    def add(self, chunks):
        self.chunks = chunks
        self.X = self.vec.fit_transform([c.text for c in chunks])
        self.groups = np.array([c.group for c in chunks])

    def search(self, query, k=4, groups=None):
        s = (self.X @ self.vec.transform([query]).T).toarray().ravel()
        if groups is not None:
            s = np.where(np.isin(self.groups, groups), s, -1.0)
        idx = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in idx if s[i] > 0]


class ChromaStore:
    """ChromaDB vector store with a metadata `where` filter on the access group.
    `embed` is a callable list[str] -> list[list[float]] (e.g. sentence-transformers)."""
    def __init__(self, embed, name="securerag"):
        import chromadb
        self.embed = embed
        self.col = chromadb.EphemeralClient().get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        self.by_id = {}

    def add(self, chunks):
        ids = [f"{c.doc_id}#{i}" for i, c in enumerate(chunks)]
        self.col.add(ids=ids, documents=[c.text for c in chunks], embeddings=self.embed([c.text for c in chunks]),
                     metadatas=[{"doc_id": c.doc_id, "group": c.group} for c in chunks])
        self.by_id = dict(zip(ids, chunks))

    def search(self, query, k=4, groups=None):
        kw = dict(query_embeddings=self.embed([query]), n_results=k)
        if groups is not None:
            kw["where"] = {"group": {"$in": list(groups)}}
        r = self.col.query(**kw)
        return [(self.by_id[i], 1.0 - d) for i, d in zip(r["ids"][0], r["distances"][0])]
