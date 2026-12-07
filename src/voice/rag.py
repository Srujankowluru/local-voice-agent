"""Chroma index over the technical notes."""

from __future__ import annotations

import hashlib
import math
import re

import chromadb

from voice.corpus import DOCS

TOKEN = re.compile(r"[a-z0-9]+")
CODE = re.compile(r"[A-Za-z]+-\d+")
STOP = {
    "what", "is", "the", "a", "an", "of", "for", "to", "and", "in", "on", "at",
    "by", "how", "when", "which", "where", "does", "do", "are", "with", "from",
}


def embed(text: str, dimensions: int = 384) -> list[float]:
    vector = [0.0] * dimensions
    tokens = [token for token in TOKEN.findall(text.lower()) if token not in STOP and len(token) > 1]
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.sha256(token.encode()).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class HashEmbedder(chromadb.EmbeddingFunction):
    def __call__(self, input):
        return [embed(text) for text in input]

    @staticmethod
    def name() -> str:
        return "hash-bow"


class DocIndex:
    def __init__(self, path: str | None = None) -> None:
        client = chromadb.PersistentClient(path) if path else chromadb.EphemeralClient()
        self.collection = client.get_or_create_collection("docs", embedding_function=HashEmbedder())
        if self.collection.count() == 0:
            self.collection.add(ids=[doc_id for doc_id, _ in DOCS], documents=[text for _, text in DOCS])

    def search(self, query: str, k: int = 3, include_codes: bool = True) -> list[dict]:
        """Hash neighbours, then any note that contains an equipment code from the query.

        Codes such as T-9 are not hash tokens: the embedder splits them and drops
        the single characters. A two-hit hash search can therefore return other
        notes that merely mention the equipment. Those notes are added after the
        hash hits so the hash ranking itself does not change.
        """
        count = min(k, self.collection.count())
        found = self.collection.query(query_texts=[query], n_results=count)
        hits = []
        for doc_id, document, distance in zip(found["ids"][0], found["documents"][0], found["distances"][0]):
            hits.append({"id": doc_id, "text": document, "distance": distance, "match": "hash"})
        seen = {hit["id"] for hit in hits}
        if not include_codes:
            return hits
        for code in equipment_codes(query):
            for doc_id, text in DOCS:
                if doc_id in seen:
                    continue
                if code in text.lower() or code in doc_id.lower():
                    hits.append({"id": doc_id, "text": text, "distance": None, "match": "equipment-code"})
                    seen.add(doc_id)
        return hits


def equipment_codes(text: str) -> list[str]:
    found = []
    for code in CODE.findall(text):
        key = code.lower()
        if key not in found:
            found.append(key)
    for letter, number in re.findall(r"\b([A-Za-z])(\d+)\b", text):
        key = f"{letter}-{number}".lower()
        if key in found:
            continue
        if any(key in doc.lower() or key in doc_id.lower() for doc_id, doc in DOCS):
            found.append(key)
    return found


def note_chunks() -> list[dict]:
    """Split a note on sentence boundaries and keep the source note id."""
    chunks = []
    for doc_id, text in DOCS:
        parts = [part.strip() for part in re.split(r"(?<=\.)\s+", text) if part.strip()]
        if not parts:
            parts = [text]
        for index, part in enumerate(parts):
            chunks.append({"chunk_id": f"{doc_id}#{index}", "id": doc_id, "text": part, "source": text})
    return chunks


def _tokens(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if token not in STOP and len(token) > 1]


def lexical_search(query: str, k: int = 5) -> list[dict]:
    """Overlap of query tokens with each note. Exact equipment codes are included, not ranked below a vague overlap."""
    query_tokens = _tokens(query)
    codes = equipment_codes(query)
    scored = []
    for doc_id, text in DOCS:
        doc_tokens = set(_tokens(text))
        overlap = sum(token in doc_tokens for token in query_tokens)
        code_hit = any(code in text.lower() or code in doc_id.lower() for code in codes)
        if overlap == 0 and not code_hit:
            continue
        scored.append((code_hit, overlap, doc_id, text))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [
        {"id": doc_id, "text": text, "distance": None, "match": "lexical"}
        for _code, _overlap, doc_id, text in scored[:k]
    ]


_DENSE = {"model": None, "error": None, "vectors": None}


def dense_status() -> dict:
    if _DENSE["model"] is not None:
        return {"available": True, "model": "sentence-transformers/all-MiniLM-L6-v2", "backend": "fastembed-onnx-cpu"}
    if _DENSE["error"]:
        return {"available": False, "error": _DENSE["error"]}
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        _DENSE["error"] = f"fastembed is not installed: {exc}"
        return {"available": False, "error": _DENSE["error"]}
    try:
        _DENSE["model"] = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:
        _DENSE["error"] = str(exc)
        return {"available": False, "error": _DENSE["error"]}
    return dense_status()


def _dense_vectors():
    if _DENSE["vectors"] is not None:
        return _DENSE["vectors"]
    status = dense_status()
    if not status["available"]:
        return None
    chunks = note_chunks()
    vectors = list(_DENSE["model"].embed([chunk["text"] for chunk in chunks]))
    _DENSE["vectors"] = (chunks, vectors)
    return _DENSE["vectors"]


def dense_search(query: str, k: int = 5) -> list[dict]:
    packed = _dense_vectors()
    if packed is None:
        return []
    chunks, vectors = packed
    query_vector = next(_DENSE["model"].embed([query]))
    import math

    def cosine(left, right) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(a * a for a in left)) or 1.0
        right_norm = math.sqrt(sum(b * b for b in right)) or 1.0
        return dot / (left_norm * right_norm)

    ranked = sorted(
        ((cosine(query_vector, vector), chunk) for vector, chunk in zip(vectors, chunks)),
        key=lambda item: item[0],
        reverse=True,
    )
    hits = []
    seen = set()
    for score, chunk in ranked:
        if chunk["id"] in seen:
            continue
        seen.add(chunk["id"])
        hits.append({"id": chunk["id"], "text": chunk["source"], "distance": 1 - score, "match": "dense"})
        if len(hits) >= k:
            break
    return hits


def hybrid_search(query: str, k: int = 5) -> list[dict]:
    """Dense and lexical ranks are fused. A note that contains a queried equipment code stays ahead of one that does not."""
    lexical_hits = lexical_search(query, k=len(DOCS))
    dense_hits = dense_search(query, k=len(DOCS)) if dense_status()["available"] else []
    scores: dict[str, float] = {}
    texts = {doc_id: text for doc_id, text in DOCS}
    for hits in (lexical_hits, dense_hits):
        for rank, hit in enumerate(hits, start=1):
            scores[hit["id"]] = scores.get(hit["id"], 0.0) + 1.0 / (60 + rank)
    codes = equipment_codes(query)

    def has_code(doc_id: str) -> bool:
        text = texts[doc_id].lower()
        return any(code in text or code in doc_id.lower() for code in codes)

    ranked = sorted(texts, key=lambda doc_id: (has_code(doc_id), scores.get(doc_id, 0.0)), reverse=True)
    hits = []
    for doc_id in ranked[:k]:
        match = "equipment-code" if codes and has_code(doc_id) else "hybrid"
        hits.append({"id": doc_id, "text": texts[doc_id], "distance": None, "match": match})
    return hits


def retrieval_comparison(pairs: list[tuple[str, str]]) -> dict:
    """Recall of the labelled note. This is not answer accuracy."""
    methods = {
        "hash": lambda text: DocIndex().search(text, k=5),
        "lexical": lambda text: lexical_search(text, k=5),
        "dense": lambda text: dense_search(text, k=5),
        "hybrid": lambda text: hybrid_search(text, k=5),
    }
    report = {"queries": len(pairs), "dense": dense_status(), "methods": {}}
    for name, search in methods.items():
        rows = []
        for text, doc_id in pairs:
            hits = search(text)
            ids = [hit["id"] for hit in hits]
            rank = ids.index(doc_id) + 1 if doc_id in ids else None
            rows.append({"question": text, "wanted": doc_id, "hits": ids, "rank": rank, "matches": [hit["match"] for hit in hits]})
        size = len(rows) or 1

        def recall(k: int, rows=rows, size=size) -> float:
            return round(sum(row["rank"] is not None and row["rank"] <= k for row in rows) / size, 4)

        report["methods"][name] = {
            "recall_at_1": recall(1),
            "recall_at_3": recall(3),
            "recall_at_5": recall(5),
            "rows": rows,
        }
    return report
