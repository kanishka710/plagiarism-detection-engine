"""Offline end-to-end tests (hashing embedder, no downloads). Paraphrase needs the real model."""
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import docx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from integrity.config import load_config  # noqa: E402
from integrity.pipeline import run  # noqa: E402
from integrity.processing.normalize import lexical_tokens  # noqa: E402

VOCAB = [f"w{chr(97 + i)}{chr(97 + j)}" for i in range(26) for j in range(26)]


def text(seed, sentences):
    rng = random.Random(seed)
    return [" ".join(rng.sample(VOCAB, 14)).capitalize() + "." for _ in range(sentences)]


def save(path, *paragraphs, table=None):
    document = docx.Document()
    for part in paragraphs:
        document.add_paragraph(" ".join(part))
    if table:
        document.add_table(rows=1, cols=1).cell(0, 0).text = " ".join(table)
    document.save(path)


@pytest.fixture
def cfg(tmp_path):
    config = load_config(str(ROOT / "config.yaml"))
    config["embedding"]["model"] = "hashing"
    config["ai"]["model"] = "none"
    config["asr"]["cache_dir"] = str(tmp_path / "cache")
    return config


def check(tmp_path, cfg):
    reports = run(str(tmp_path / "in"), str(tmp_path / "out"), cfg, str(tmp_path / "none"))
    return {r["document_id"]: r for r in reports}


def test_copy_bad_files_and_self_exclusion(tmp_path, cfg):
    folder = tmp_path / "in"
    folder.mkdir()
    original = text(1, 12)
    save(folder / "a.docx", original)
    shutil.copy(folder / "a.docx", folder / "renamed.DOCX")
    save(folder / "partial.docx", text(2, 20), table=original[:3])
    save(folder / "clean.docx", text(3, 12))
    (folder / "empty.pdf").write_bytes(b"")
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    (folder / "notes.xyz").write_bytes(b"x")
    got = check(tmp_path, cfg)
    assert got["a.docx"]["scores"]["peer_similarity_percentage"] == 100
    assert all(m["matched_file"] != "a.docx" for m in got["a.docx"]["peer_matches"])
    assert 8 < got["partial.docx"]["scores"]["peer_similarity_percentage"] < 25
    assert got["clean.docx"]["scores"]["peer_similarity_percentage"] == 0
    for name in ("empty.pdf", "broken.pdf", "notes.xyz"):
        assert got[name]["total_integrity_risk"] == "NOT_EVALUATED"
        assert got[name]["scores"]["peer_similarity_percentage"] is None
    assert json.loads((tmp_path / "out" / "a.docx.json").read_text())["status"] == "OK"


@pytest.mark.parametrize("originals", [0, 15])
def test_shared_prompt_is_discounted(tmp_path, cfg, originals):
    folder = tmp_path / "in"
    folder.mkdir()
    prompt = text(99, 8)
    for i in range(5):
        save(folder / f"p{i}.docx", prompt, text(i, 10))  # prompt is ~44% of each file
    for i in range(originals):
        save(folder / f"o{i}.docx", text(100 + i, 10))
    got = check(tmp_path, cfg)
    for i in range(5):
        assert got[f"p{i}.docx"]["scores"]["peer_similarity_percentage"] == 0
        assert len(got[f"p{i}.docx"]["discounted_passages"]) == 8


def test_identical_resubmissions_are_not_templates(tmp_path, cfg):
    folder = tmp_path / "in"
    folder.mkdir()
    body = text(5, 12)
    for i in range(5):
        save(folder / f"c{i}.docx", body)
    assert check(tmp_path, cfg)["c0.docx"]["scores"]["peer_similarity_percentage"] == 100


def test_number_normalization():
    assert lexical_tokens("fell four point two percent") == lexical_tokens("fell 4.2%")


def test_cross_modal_timestamps(tmp_path, cfg, monkeypatch):
    """Real audio path with a stubbed transcript, so no Whisper download is needed."""
    import imageio_ffmpeg

    from integrity.extractors import video

    folder = tmp_path / "in"
    folder.mkdir()
    body = text(7, 12)
    save(folder / "report.docx", body)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=s=320x240:d=10",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=10", "-shortest",
                    "-pix_fmt", "yuv420p", str(folder / "pitch.mp4")], check=True)
    spoken = " ".join(body[3:6]).split()
    words = [[w, 2 + i * 0.1, 2.1 + i * 0.1] for i, w in enumerate(spoken)]
    monkeypatch.setattr(video, "_transcribe", lambda audio, asr: words)
    got = check(tmp_path, cfg)
    match = got["pitch.mp4"]["multimodal_matches"][0]
    assert match["matched_file"] == "report.docx"
    assert match["location"]["query_timestamp"].startswith("00:00:02")
    assert got["report.docx"]["multimodal_matches"][0]["location"]["matched_timestamp"]


def test_pdf_pages_and_furniture(tmp_path):
    from scripts.make_dataset import write_pdf

    from integrity.extractors.router import extract

    write_pdf(tmp_path / "a.pdf", [" ".join(text(i, 8)) for i in range(20)])
    doc = extract(tmp_path / "a.pdf", "a.pdf", {})
    assert max(b.location.page for b in doc.blocks) >= 3
    assert not any("Case Competition Submission" in b.text for b in doc.blocks)


def test_external_and_shared_source(tmp_path, cfg):
    folder, reference = tmp_path / "in", tmp_path / "ref"
    folder.mkdir()
    reference.mkdir()
    article = text(11, 10)
    (reference / "r1.txt").write_text(" ".join(article), encoding="utf-8")
    (reference / "sources.json").write_text(json.dumps({"r1.txt": {"title": "Article"}}))
    for i in range(2):
        save(folder / f"s{i}.docx", text(20 + i, 10), article[:5])
    got = run(str(folder), str(tmp_path / "out"), cfg, str(reference))
    assert got[0]["scores"]["external_similarity_percentage"] > 20
    assert got[0]["external_matches"][0]["title"] == "Article"
    assert got[0]["peer_matches"][0]["shared_external_source"] == "r1.txt"
