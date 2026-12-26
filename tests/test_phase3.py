"""Phase 3 tests: templates (auto and --template), external corpus, and AI short-text guard."""
import json
import random
from pathlib import Path
from typing import List

import docx

from integrity.config import load_config
from integrity.detection.ai import AIDetector
from integrity.pipeline import run

ROOT = Path(__file__).resolve().parents[1]
VOCAB = [f"p{chr(97 + i)}{chr(97 + j)}" for i in range(26) for j in range(26)]


def _sentences(seed: int, count: int, words: int = 14) -> List[str]:
    rng = random.Random(seed)
    return [" ".join(rng.sample(VOCAB, words)).capitalize() + "." for _ in range(count)]


def _save_docx(path: Path, *paragraphs: List[str]) -> None:
    doc = docx.Document()
    for para in paragraphs:
        doc.add_paragraph(" ".join(para))
    doc.save(path)


def _offline_cfg(tmp_path: Path) -> dict:
    cfg = load_config(str(ROOT / "config.yaml"))
    cfg["embedding"]["model"] = "hashing"
    cfg["ai"]["model"] = "none"
    cfg["asr"]["cache_dir"] = str(tmp_path / "cache")
    return cfg


def test_five_prompt_docs_in_twenty_are_discounted_with_zero_peer_matches(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    prompt = _sentences(701, 10)  # ~140-word shared prompt
    for i in range(5):
        _save_docx(in_dir / f"prompt_{i}.docx", prompt, _sentences(800 + i, 14))
    for i in range(15):
        _save_docx(in_dir / f"plain_{i}.docx", _sentences(900 + i, 14))
    reports = {
        r["document_id"]: r
        for r in run(str(in_dir), str(tmp_path / "out"), _offline_cfg(tmp_path), str(tmp_path / "no_ref"))
    }
    for i in range(5):
        rep = reports[f"prompt_{i}.docx"]
        assert rep["scores"]["peer_similarity_percentage"] == 0.0
        assert len(rep["discounted_passages"]) == 10
        assert rep["peer_matches"] == []


def test_explicit_template_flag_discounts_even_two_documents(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    prompt = _sentences(710, 8)
    tmpl = tmp_path / "prompt.txt"
    tmpl.write_text(" ".join(prompt), encoding="utf-8")
    _save_docx(in_dir / "a.docx", prompt, _sentences(711, 12))
    _save_docx(in_dir / "b.docx", prompt, _sentences(712, 12))
    reports = {
        r["document_id"]: r
        for r in run(
            str(in_dir),
            str(tmp_path / "out"),
            _offline_cfg(tmp_path),
            str(tmp_path / "no_ref"),
            template_path=str(tmpl),
        )
    }
    for name in ("a.docx", "b.docx"):
        assert reports[name]["scores"]["peer_similarity_percentage"] == 0.0
        assert len(reports[name]["discounted_passages"]) == 8


def test_five_identical_copies_are_not_discounted_as_templates(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    body = _sentences(720, 12)
    for i in range(5):
        _save_docx(in_dir / f"dup_{i}.docx", body)
    reports = {
        r["document_id"]: r
        for r in run(str(in_dir), str(tmp_path / "out"), _offline_cfg(tmp_path), str(tmp_path / "no_ref"))
    }
    for i in range(5):
        rep = reports[f"dup_{i}.docx"]
        assert rep["discounted_passages"] == []
        assert rep["scores"]["peer_similarity_percentage"] == 100.0


def test_external_corpus_citation_and_metadata(tmp_path):
    in_dir, ref_dir = tmp_path / "in", tmp_path / "ref"
    in_dir.mkdir()
    ref_dir.mkdir()
    article = _sentences(730, 10)
    (ref_dir / "ref_a.txt").write_text(" ".join(article), encoding="utf-8")
    (ref_dir / "sources.json").write_text(
        json.dumps({"ref_a.txt": {"title": "Regional Rail Study", "url": "", "synthetic": True}}),
        encoding="utf-8",
    )
    _save_docx(in_dir / "sub.docx", _sentences(731, 10), article[:4])
    reports = run(str(in_dir), str(tmp_path / "out"), _offline_cfg(tmp_path), str(ref_dir))
    ext = reports[0]["external_matches"]
    assert ext and ext[0]["matched_file"] == "ref_a.txt"
    assert ext[0]["title"] == "Regional Rail Study"
    assert reports[0]["scores"]["external_similarity_percentage"] > 20.0


def test_ai_detector_returns_null_for_short_text():
    cfg = load_config(str(ROOT / "config.yaml"))["ai"]
    cfg["model"] = "none"
    det = AIDetector(cfg)
    result = det.score(["Short snippet with fewer than eighty words total."], False)
    assert result["probability"] is None
    assert result["classifier_score"] is None
    assert result["confidence"] == "low"
    assert result["note"] == "insufficient_text"
