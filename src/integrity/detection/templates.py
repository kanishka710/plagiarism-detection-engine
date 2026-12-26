"""Mark shared prompts so they never count. Lexical evidence only for auto-detection."""
import math
import re
from collections import Counter
from typing import List, Optional

from ..models import Document
from ..processing.normalize import lexical_tokens
from .lexical import shingles

_CITATION = re.compile(r"^\s*[\"']|\([A-Z][^()]*\b(19|20)\d\d\)|^\s*\[\d+\]")


def mark_templates(docs: List[Document], cfg, template_text: Optional[str] = None,
                   embedder=None, template_sentences: Optional[List[str]] = None) -> None:
    if template_text:
        _mark_explicit(docs, template_text, embedder, template_sentences or [])
    size, share = cfg["shingle_words"], cfg["shingle_share"]
    tokens = {d.doc_id: [lexical_tokens(s.text) for s in d.sentences] for d in docs}
    distinct = {}  # identical content counts once, so resubmitted copies are not "templates"
    for doc in docs:
        flat = [t for sentence in tokens[doc.doc_id] for t in sentence]
        distinct.setdefault(" ".join(flat), flat)
    frequency = Counter(g for flat in distinct.values() for g in shingles(flat, size))
    short = Counter()
    for doc in docs:
        short.update({tuple(t) for t in tokens[doc.doc_id] if len(t) < size})
    needed = max(cfg["min_docs"], math.ceil(cfg["min_doc_fraction"] * len(distinct)))
    for doc in docs:
        flags = []
        for sent in tokens[doc.doc_id]:
            grams = shingles(sent, size)
            if not grams:
                flags.append(False)
            elif len(sent) < size:
                flags.append(short[tuple(sent)] >= needed and len(distinct) >= needed)
            else:
                flags.append(sum(frequency[g] >= needed for g in grams) / len(grams) >= share)
        _apply_runs(doc, flags, cfg["position_fraction"])


def _apply_runs(doc: Document, flags: List[bool], fraction: float) -> None:
    """Discount a run of common sentences only if it STARTS early or looks like a citation."""
    total = sum(s.n_words for s in doc.sentences) or 1
    seen, run_ok = 0, False
    for sentence, flag in zip(doc.sentences, flags):
        if flag:
            run_ok = run_ok or seen / total < fraction or bool(_CITATION.search(sentence.text))
            sentence.is_template = sentence.is_template or run_ok
        else:
            run_ok = False
        seen += sentence.n_words


def _mark_explicit(docs, template_text, embedder, template_sentences) -> None:
    grams = shingles(lexical_tokens(template_text), 5)
    vectors = embedder.encode(template_sentences) if template_sentences else None
    for doc in docs:
        own = embedder.encode([s.text for s in doc.sentences]) if vectors is not None else None
        for i, sentence in enumerate(doc.sentences):
            mine = shingles(lexical_tokens(sentence.text), 5)
            lexical = mine and len(mine & grams) / len(mine) >= 0.8
            semantic = own is not None and len(sentence.text.split()) >= 6 \
                and float((vectors @ own[i]).max()) >= 0.9
            sentence.is_template = bool(lexical or semantic)
