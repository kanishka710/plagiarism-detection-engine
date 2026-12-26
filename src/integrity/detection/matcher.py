"""Retrieve broadly (sentences, windows, shared 5-grams), then verify sentence by sentence."""
from collections import defaultdict
from typing import Dict, List

from ..index.vector_store import VectorStore
from ..models import Document, SentenceMatch
from ..processing.normalize import lexical_tokens
from ..processing.segment import chunks, windows
from .lexical import containment, shingles

RANK = {"EXACT_COPY": 3, "NEAR_VERBATIM": 2, "PARAPHRASED": 1, "POSSIBLE": 0}


class Corpus:
    """A searchable set of documents: one instance for peers, one for references."""

    def __init__(self, embedder, cfg):
        self.embedder, self.cfg = embedder, cfg
        self.docs: Dict[str, Document] = {}
        self.vectors, self.windows, self.window_vectors = {}, {}, {}
        self.chunks, self.chunk_vectors = {}, {}
        self.sentence_store, self.window_store = VectorStore(), VectorStore()
        self.grams = defaultdict(set)

    def prepare(self, doc: Document) -> None:
        """Embed a document. Call for every query document, even ones not indexed."""
        seg = self.cfg["segmentation"]
        text = lambda ids: " ".join(doc.sentences[i].text for i in ids)
        self.vectors[doc.doc_id] = self.embedder.encode([s.text for s in doc.sentences])
        wins = windows(doc, seg["window_sentences"])
        self.windows[doc.doc_id] = wins
        self.window_vectors[doc.doc_id] = self.embedder.encode([text(w) for w in wins])
        parts = chunks(doc, self.embedder.count_tokens, seg["chunk_tokens"], seg["chunk_overlap"])
        self.chunks[doc.doc_id] = parts
        self.chunk_vectors[doc.doc_id] = self.embedder.encode([text(c) for c in parts])

    def add(self, doc: Document) -> None:
        self.prepare(doc)
        self.docs[doc.doc_id] = doc
        ids = [s.index for s in doc.sentences if s.eligible]
        self.sentence_store.add(doc.doc_id, ids, self.vectors[doc.doc_id][ids])
        self.window_store.add(doc.doc_id, self.windows[doc.doc_id], self.window_vectors[doc.doc_id])
        for i in ids:
            tokens = lexical_tokens(doc.sentences[i].text)
            for gram in shingles(tokens, 5) if len(tokens) >= 5 else ():
                self.grams[gram].add((doc.doc_id, i))


def match_document(query: Document, own: Corpus, sources: Corpus) -> List[SentenceMatch]:
    """Best match per (query sentence, source document). `own` holds the query's vectors."""
    cfg = sources.cfg["matching"]
    exclude = query.doc_id if own is sources else ""
    vectors = own.vectors[query.doc_id]
    eligible = [s.index for s in query.sentences if s.eligible]
    candidates: Dict[tuple, float] = {}  # (query idx, source doc, source idx) -> window cosine

    def offer(i, doc_id, j, window_cos=0.0):
        key = (i, doc_id, j)
        candidates[key] = max(candidates.get(key, 0.0), window_cos)

    hits = sources.sentence_store.search(vectors[eligible], cfg["top_k"], exclude)
    for i, row in zip(eligible, hits):
        for doc_id, j, cos in row:
            if cos >= cfg["recall"]:
                offer(i, doc_id, j)
    wins = own.windows[query.doc_id]
    hits = sources.window_store.search(own.window_vectors[query.doc_id], cfg["top_k"], exclude)
    for window, row in zip(wins, hits):
        for doc_id, source_window, cos in row:
            if cos >= cfg["recall"]:
                for i in window:
                    sims = sources.vectors[doc_id][list(source_window)] @ vectors[i]
                    offer(i, doc_id, source_window[int(sims.argmax())], cos)
    for i in eligible:
        tokens = lexical_tokens(query.sentences[i].text)
        for gram in shingles(tokens, 5) if len(tokens) >= 5 else ():
            for doc_id, j in sources.grams.get(gram, ()):
                if doc_id != exclude:
                    offer(i, doc_id, j)

    # short sentences never share a 5-gram, so also check neighbours of real candidates
    by_index = {s.index: s for s in query.sentences}
    for (i, doc_id, j), _ in list(candidates.items()):
        for step in (-1, 1):
            a, b = i + step, j + step
            if (a in by_index and by_index[a].eligible and 0 <= b < len(sources.docs[doc_id].sentences)
                    and by_index[a].n_words < cfg["min_sentence_words"]):
                offer(a, doc_id, b)

    best: Dict[tuple, SentenceMatch] = {}
    for (i, doc_id, j), window_cos in candidates.items():
        source = sources.docs[doc_id].sentences[j]
        cos = float(vectors[i] @ sources.vectors[doc_id][j])
        share = containment(query.sentences[i].text, source.text)
        if share >= cfg["exact_containment"]:
            kind = "EXACT_COPY"
        elif cos >= cfg["tau_sentence"] or (window_cos >= cfg["tau_window"] and cos >= cfg["tau_floor"]):
            kind = "NEAR_VERBATIM" if share >= cfg["near_containment"] else "PARAPHRASED"
        elif cos >= cfg["recall"]:
            kind = "POSSIBLE"
        else:
            continue
        found = SentenceMatch(i, doc_id, j, cos, share, kind)
        old = best.get((i, doc_id))
        if old is None or (RANK[kind], cos) > (RANK[old.match_type], old.cosine):
            best[(i, doc_id)] = found

    # a short sentence counts only next to a counted match from the same source
    counted = {k for k, m in best.items()
               if m.counted and query.sentences[k[0]].n_words >= cfg["min_sentence_words"]}
    changed = True
    while changed:
        changed = False
        for (i, doc_id), m in best.items():
            if m.counted and (i, doc_id) not in counted and (
                    (i - 1, doc_id) in counted or (i + 1, doc_id) in counted):
                counted.add((i, doc_id))
                changed = True
    return [m for k, m in sorted(best.items()) if not m.counted or k in counted]
