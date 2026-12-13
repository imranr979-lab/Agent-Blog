from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import governance

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are", "with", "as", "by", "it", "this", "that"}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    tenant: str
    groups: frozenset
    title: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def _chunk(text: str, size: int = 80, overlap: int = 15) -> list[str]:
    words, out, i = text.split(), [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        i += size - overlap
    return out


class GovernedIndex:
    def __init__(self):
        self.chunks: dict[str, Chunk] = {}
        self._doc_hash: dict[str, str] = {}
        self.quarantined: dict[str, str] = {}            # doc_id -> reason (for human review)

    def ingest(self, doc_id: str, text: str, tenant: str, groups: set[str], title: str = "") -> str:
        """Returns 'indexed', 'unchanged' or 'quarantined'."""
        if governance.is_suspicious(text):
            self.quarantined[doc_id] = "possible prompt injection"
            self.delete(doc_id)                           # a poisoned new version must not leave the old text live either
            return "quarantined"
        h = hashlib.sha256(f"{tenant}|{sorted(groups)}|{text}".encode()).hexdigest()
        if self._doc_hash.get(doc_id) == h:
            return "unchanged"
        self.delete(doc_id)
        self.quarantined.pop(doc_id, None)
        for i, piece in enumerate(_chunk(governance.clean_text(text, 200_000))):
            c = Chunk(f"{doc_id}:{i}", doc_id, tenant, frozenset(groups), title or doc_id, piece)
            self.chunks[c.id] = c
        self._doc_hash[doc_id] = h
        return "indexed"

    def delete(self, doc_id: str) -> None:
        for cid in [c for c, ch in self.chunks.items() if ch.doc_id == doc_id]:
            del self.chunks[cid]
        self._doc_hash.pop(doc_id, None)

    def allowed(self, tenant: str, groups: set[str]) -> list[Chunk]:
        """ACL filter. A chunk is visible only to its own tenant and to callers sharing at least one group
        (or when the chunk is in the implicit 'all' group)."""
        g = set(groups)
        return [c for c in self.chunks.values() if c.tenant == tenant and (c.groups & g or "all" in c.groups)]

    def search(self, query: str, tenant: str, groups: set[str], k: int = 4, min_score: float = 0.05) -> list[SearchHit]:
        pool = self.allowed(tenant, groups)                 # filter FIRST: ranking never sees forbidden text
        if not pool:
            return []
        docs = [_tokens(c.text) for c in pool]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}   # always positive
        q = Counter(_tokens(query))
        qn = math.sqrt(sum((idf.get(t, 0) * c) ** 2 for t, c in q.items())) or 1.0
        hits = []
        for c, d in zip(pool, docs):
            tf = Counter(d)
            dn = math.sqrt(sum((idf[t] * v) ** 2 for t, v in tf.items())) or 1.0
            score = sum(idf.get(t, 0) * qc * idf[t] * tf[t] for t, qc in q.items() if t in tf) / (qn * dn)
            if score >= min_score:
                hits.append(SearchHit(c, round(score, 4)))
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:k]


def load_kb_dir(path: str | Path, tenant: str, groups: set[str]) -> GovernedIndex:
    """Index every .md/.txt file in a folder for one tenant/group set (simple demo loader)."""
    idx = GovernedIndex()
    for f in sorted(Path(path).glob("**/*")):
        if f.suffix.lower() in {".md", ".txt"} and f.is_file():
            idx.ingest(f.relative_to(path).as_posix(), f.read_text(encoding="utf-8", errors="ignore"), tenant, groups, f.stem)
    return idx
