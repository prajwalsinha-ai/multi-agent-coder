"""Internal RAG: a tiny TF-IDF vector store over local docs.

Files under a docs directory are split into chunks, each chunk keeps its
file path and line numbers, and search ranks chunks by cosine similarity
over TF-IDF vectors. Every hit carries a citation like
docs/Security/Policy.md:4, so the researcher agent can point at the exact
line it used. Standard library only, no embeddings service needed.
"""

import json
import math
import os
import re

WORD_RE = re.compile(r"[a-z0-9]+")
CHUNK_WORDS = 120


def _tokenize(text):
    return WORD_RE.findall(text.lower())


def _chunks_for_file(path, rel):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    chunks, buf, start = [], [], 0
    for i, line in enumerate(lines, start=1):
        if not buf:
            start = i
        buf.append(line)
        if sum(len(_tokenize(l)) for l in buf) >= CHUNK_WORDS:
            chunks.append({"file": rel, "start_line": start,
                           "end_line": i, "text": "".join(buf)})
            buf = []
    if buf:
        chunks.append({"file": rel, "start_line": start,
                       "end_line": len(lines), "text": "".join(buf)})
    return chunks


class DocIndex:
    def __init__(self, chunks=None):
        self.chunks = chunks or []
        self.idf = {}
        self.vectors = []  # per-chunk {word: tf-idf}

    @classmethod
    def build(cls, docs_dir):
        base = os.path.basename(os.path.abspath(docs_dir))
        chunks = []
        for root, _dirs, files in os.walk(docs_dir):
            for name in sorted(files):
                if not name.endswith((".md", ".txt")):
                    continue
                path = os.path.join(root, name)
                rel = os.path.join(base, os.path.relpath(path, docs_dir))
                chunks.extend(_chunks_for_file(path, rel))
        index = cls(chunks)
        index._compute_vectors()
        return index

    def _compute_vectors(self):
        df = {}
        for chunk in self.chunks:
            for word in set(_tokenize(chunk["text"])):
                df[word] = df.get(word, 0) + 1
        n = max(len(self.chunks), 1)
        self.idf = {w: math.log(n / c) + 1.0 for w, c in df.items()}
        self.vectors = []
        for chunk in self.chunks:
            vec, words = {}, _tokenize(chunk["text"])
            for word in words:
                vec[word] = vec.get(word, 0) + 1
            total = len(words) or 1
            self.vectors.append({w: (count / total) * self.idf.get(w, 0.0)
                                 for w, count in vec.items()})

    def search(self, query, top_k=3):
        qvec = {}
        for word in _tokenize(query):
            qvec[word] = qvec.get(word, 0) + 1
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            dot = sum(qvec.get(w, 0) * v for w, v in vec.items())
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            scored.append((dot / (qnorm * norm), chunk))
        scored.sort(key=lambda s: -s[0])
        return [{"file": c["file"],
                 "lines": "%d-%d" % (c["start_line"], c["end_line"]),
                 "text": c["text"].strip(), "score": round(s, 3)}
                for s, c in scored[:top_k] if s > 0]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chunks": self.chunks}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        index = cls(data["chunks"])
        index._compute_vectors()
        return index
