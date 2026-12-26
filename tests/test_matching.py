"""Phase 2 tests: vector store self-exclusion, coverage union, short passages, and alignment."""
import random
from pathlib import Path
from typing import List

import docx
import numpy as np
import pytest

from integrity.config import load_config
from integrity.detection.matcher import Corpus, match_document
from integrity.index.embedder import HashingEmbedder
from integrity.index.vector_store import VectorStore
from integrity.models import Block, Document, Location
from integrity.pipeline import run
from integrity.processing.segment import split_sentences
from integrity.scoring import coverage

ROOT = Path(__file__).resolve().parents[1]
VOCAB = [f"t{chr(97 + i)}{chr(97 + j)}" for i in range(26) for j in range(26)]


def _make_sentences(seed: int, count: int, words: int = 14) -> List[str]:
    rng = random.Random(seed)
    return [" ".join(rng.sample(VOCAB, words)).capitalize() + "." for _ in range(count)]


def _save_docx(path: Path, sentences: List[str]) -> None:
    doc = docx.Document()
    doc.add_paragraph(" ".join(sentences))
    doc.save(path)


def _offline_cfg(tmp_path: Path) -> dict:
    cfg = load_config(str(ROOT / "config.yaml"))
    cfg["embedding"]["model"] = "hashing"
    cfg["ai"]["model"] = "none"
    cfg["asr"]["cache_dir"] = str(tmp_path / "cache")
    return cfg


def test_three_identical_sources_cap_coverage_at_100(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    body = _make_sentences(10, 12)
    for name in ("q.docx", "s1.docx", "s2.docx", "s3.docx"):
        _save_docx(in_dir / name, body)
    reports = {r["document_id"]: r for r in run(str(in_dir), str(tmp_path / "out"),
                                                _offline_cfg(tmp_path), str(tmp_path / "none"))}
    assert reports["q.docx"]["scores"]["peer_similarity_percentage"] == 100.0
    assert len(reports["q.docx"]["peer_matches"]) == 3
    assert all(m["matched_file"] != "q.docx" for m in reports["q.docx"]["peer_matches"])


def test_short_copied_passage_in_long_document_is_found(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    source_body = _make_sentences(21, 50)
    planted = source_body[20:22]  # 2 sentences (~4% of a 50-sentence doc)
    query_body = _make_sentences(22, 24) + planted + _make_sentences(23, 24)
    _save_docx(in_dir / "source.docx", source_body)
    _save_docx(in_dir / "query.docx", query_body)
    reports = {r["document_id"]: r for r in run(str(in_dir), str(tmp_path / "out"),
                                                _offline_cfg(tmp_path), str(tmp_path / "none"))}
    q_report = reports["query.docx"]
    assert q_report["peer_matches"], "expected short 2-sentence copy to be found"
    assert q_report["peer_matches"][0]["matched_file"] == "source.docx"
    assert q_report["peer_matches"][0]["match_type"] == "EXACT_COPY"
    assert 2.0 <= q_report["scores"]["peer_similarity_percentage"] <= 7.0


def test_self_exclusion_does_not_crowd_out_neighbors():
    store = VectorStore()
    dim = 8
    self_vecs = np.tile(np.array([1.0] + [0.0] * (dim - 1), dtype=np.float32), (25, 1))
    other_vec = np.array([[0.99, 0.14106736] + [0.0] * (dim - 2)], dtype=np.float32)
    other_vec /= np.linalg.norm(other_vec, axis=1, keepdims=True)
    store.add("self.pdf", list(range(25)), self_vecs)
    store.add("other.pdf", [0], other_vec)

    hits = store.search(self_vecs[:1], k=5, exclude="self.pdf")[0]
    assert len(hits) == 1
    assert hits[0][0] == "other.pdf"
    assert hits[0][2] == pytest.approx(0.99, abs=1e-3)


class _ScriptedEmbedder:
    """Deterministic unit-vector embedder to test window-assisted paraphrase acceptance."""

    def __init__(self, table: dict, dim: int = 8):
        self.table = table
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            if text in self.table:
                vec = np.array(self.table[text], dtype=np.float32)
            else:
                # Orthogonal default vector per distinct text bucket.
                vec = np.zeros(self.dim, dtype=np.float32)
                vec[(hash(text) % (self.dim - 2)) + 2] = 1.0
            norm = np.linalg.norm(vec)
            out[row] = vec / norm if norm else vec
        return out

    def count_tokens(self, text: str) -> int:
        return int(len(text.split()) * 1.3) + 1


def test_window_assisted_paraphrase_match_and_low_containment(tmp_path):
    q_sents = [
        "Revenue declined sharply after regional distributors delayed winter shipments.",
        "Warehouse teams faced elevated overtime expenses during late quarter recovery.",
        "Management postponed branch expansion until carrier reliability stabilized again.",
    ]
    s_sents = [
        "Income dropped markedly once area suppliers postponed cold-season deliveries.",
        "Depot staff absorbed higher extra-hour wages throughout year-end restocking.",
        "Executives paused new outlet openings awaiting dependable freight schedules.",
    ]
    q_window = " ".join(q_sents)
    s_window = " ".join(s_sents)

    # Set individual sentence cosine = 0.72 (below tau_sentence=0.80, above tau_floor=0.65),
    # and window cosine = 0.85 (above tau_window=0.80) -> accepted as PARAPHRASED.
    table = {
        q_sents[0]: [1.0, 0.0, 0, 0, 0, 0, 0, 0],
        s_sents[0]: [0.72, float(np.sqrt(1 - 0.72 ** 2)), 0, 0, 0, 0, 0, 0],
        q_sents[1]: [0, 0, 1.0, 0, 0, 0, 0, 0],
        s_sents[1]: [0, 0, 0.72, float(np.sqrt(1 - 0.72 ** 2)), 0, 0, 0, 0],
        q_sents[2]: [0, 0, 0, 0, 1.0, 0, 0, 0],
        s_sents[2]: [0, 0, 0, 0, 0.72, float(np.sqrt(1 - 0.72 ** 2)), 0, 0],
        q_window: [0, 0, 0, 0, 0, 0, 1.0, 0.0],
        s_window: [0, 0, 0, 0, 0, 0, 0.85, float(np.sqrt(1 - 0.85 ** 2))],
    }
    embedder = _ScriptedEmbedder(table)
    cfg = _offline_cfg(tmp_path)

    doc_q = Document("q.docx", "docx", blocks=[Block(" ".join(q_sents), Location(paragraph=1))])
    doc_s = Document("s.docx", "docx", blocks=[Block(" ".join(s_sents), Location(paragraph=1))])
    split_sentences(doc_q, embedder.count_tokens, 220)
    split_sentences(doc_s, embedder.count_tokens, 220)

    corpus = Corpus(embedder, cfg)
    corpus.add(doc_q)
    corpus.add(doc_s)
    matches = match_document(doc_q, corpus, corpus)
    counted = [m for m in matches if m.counted]
    assert len(counted) == 3
    assert all(m.match_type == "PARAPHRASED" for m in counted)
    assert all(m.containment < 0.3 for m in counted)
    assert coverage(doc_q, [m.query_index for m in counted]) == 100.0


def test_short_sentence_does_not_match_alone_without_neighbor(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    short_line = "Summary results remain unchanged."
    _save_docx(in_dir / "a.docx", _make_sentences(31, 10) + [short_line] + _make_sentences(32, 10))
    _save_docx(in_dir / "b.docx", _make_sentences(33, 10) + [short_line] + _make_sentences(34, 10))
    reports = {r["document_id"]: r for r in run(str(in_dir), str(tmp_path / "out"),
                                                _offline_cfg(tmp_path), str(tmp_path / "none"))}
    assert reports["a.docx"]["scores"]["peer_similarity_percentage"] == 0.0
    assert reports["b.docx"]["scores"]["peer_similarity_percentage"] == 0.0
