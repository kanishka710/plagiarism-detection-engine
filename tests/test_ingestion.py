"""Phase 1 ingestion tests: extraction, normalization, segmentation, bad files, and --dump."""
import json
import subprocess
import sys
from pathlib import Path

import docx
import imageio_ffmpeg
import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from integrity.config import load_config  # noqa: E402
from integrity.extractors import video  # noqa: E402
from integrity.extractors.router import extract, list_files  # noqa: E402
from integrity.index.embedder import HashingEmbedder  # noqa: E402
from integrity.models import Block, Document, Location  # noqa: E402
from integrity.pipeline import dump_documents, run  # noqa: E402
from integrity.processing.normalize import normalize_text  # noqa: E402
from integrity.processing.segment import chunks, split_sentences  # noqa: E402


def _make_multipage_pdf(path: Path) -> None:
    pdf = pymupdf.open()
    for page_num in range(1, 5):
        page = pdf.new_page(width=595, height=842)
        # Running header in top 8% (y < 67.36) and footer in bottom 8% (y > 774.64).
        page.insert_text((72, 30), "Annual Competition Submission", fontsize=10)
        page.insert_text((72, 815), f"Page {page_num} of 4", fontsize=10)
        body = (
            f"Section {page_num} analyzes regional demand shifts across urban centers. "
            f"Inventory buffers remained disciplined throughout quarter {page_num}. "
            f"Management reported stable freight costs on page {page_num}."
        )
        page.insert_textbox(pymupdf.Rect(72, 120, 520, 400), body, fontsize=11)
    pdf.save(str(path))
    pdf.close()


def _make_encrypted_pdf(path: Path) -> None:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "Protected confidential analysis that requires a password.")
    pdf.save(
        str(path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    pdf.close()


def _make_image_only_pdf(path: Path) -> None:
    pdf = pymupdf.open()
    page = pdf.new_page(width=300, height=300)
    page.draw_rect(pymupdf.Rect(40, 40, 260, 260), fill=(0.2, 0.4, 0.7))
    pdf.save(str(path))
    pdf.close()


def _make_docx_with_table(path: Path) -> None:
    doc = docx.Document()
    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph("Opening paragraph introduces the operating plan.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Alpha table cell text."
    table.cell(0, 1).text = "Beta table cell text."
    # Merge bottom row so deduplication is exercised.
    merged = table.cell(1, 0).merge(table.cell(1, 1))
    merged.text = "Merged summary row appears once."
    doc.add_paragraph("Closing paragraph summarizes expected margins.")
    doc.add_heading("References", level=1)
    doc.add_paragraph("Smith, J. (2024). Supply Chain Logistics. Journal of Operations.")
    doc.save(str(path))


def _make_video(path: Path, with_audio: bool, silent: bool = True) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
           "color=c=black:s=160x120:d=2"]
    if with_audio:
        audio_src = "anullsrc=r=16000:cl=mono" if silent else "sine=frequency=440:duration=2"
        cmd += ["-f", "lavfi", "-i", audio_src, "-shortest"]
    cmd += ["-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)


def _cfg():
    cfg = load_config(str(ROOT / "config.yaml"))
    cfg["embedding"]["model"] = "hashing"
    cfg["ai"]["model"] = "none"
    return cfg


@pytest.fixture(scope="module")
def fixtures() -> Path:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    _make_multipage_pdf(FIXTURES / "multipage.pdf")
    _make_encrypted_pdf(FIXTURES / "encrypted.pdf")
    _make_image_only_pdf(FIXTURES / "image_only.pdf")
    _make_docx_with_table(FIXTURES / "with_table.docx")
    _make_video(FIXTURES / "silent.mp4", with_audio=True, silent=True)
    _make_video(FIXTURES / "no_audio.mp4", with_audio=False)
    (FIXTURES / "zero_byte.pdf").write_bytes(b"")
    (FIXTURES / "corrupt.pdf").write_bytes(b"definitely not a valid pdf file")
    (FIXTURES / "corrupt_sig.pdf").write_bytes(b"%PDF-1.4 truncated garbage")
    (FIXTURES / "encrypted.docx").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    (FIXTURES / "unsupported.xyz").write_bytes(b"plain bytes")
    return FIXTURES


def test_docx_table_order_merged_dedup_and_references(fixtures):
    doc = extract(fixtures / "with_table.docx", "with_table.docx", _cfg())
    assert doc.status == "OK"
    texts = [b.text for b in doc.blocks]
    kinds = [b.kind for b in doc.blocks]
    assert texts[0] == "Executive Summary" and kinds[0] == "heading"
    assert texts[1] == "Opening paragraph introduces the operating plan."
    assert texts[2] == "Alpha table cell text." and kinds[2] == "table"
    assert texts[3] == "Beta table cell text." and kinds[3] == "table"
    assert texts.count("Merged summary row appears once.") == 1
    assert texts[5] == "Closing paragraph summarizes expected margins."
    assert doc.blocks[2].location.heading == "Executive Summary"
    assert doc.blocks[0].location.page is None
    assert doc.blocks[0].location.paragraph == 1

    split_sentences(doc, HashingEmbedder().count_tokens, max_tokens=220)
    ref_sentences = [s for s in doc.sentences if s.is_reference]
    assert any("Smith" in s.text for s in ref_sentences)
    assert all(not s.eligible for s in ref_sentences)


def test_pdf_furniture_removed_and_page_numbers_preserved(fixtures):
    doc = extract(fixtures / "multipage.pdf", "multipage.pdf", _cfg())
    assert doc.status == "OK"
    joined = "\n".join(b.text for b in doc.blocks)
    assert "Annual Competition Submission" not in joined
    assert "Page 1 of 4" not in joined
    assert "Page 4 of 4" not in joined

    split_sentences(doc, HashingEmbedder().count_tokens, max_tokens=220)
    pages_seen = sorted({s.location.page for s in doc.sentences})
    assert pages_seen == [1, 2, 3, 4]
    for page_num in range(1, 5):
        page_sents = [s.text for s in doc.sentences if s.location.page == page_num]
        assert any(f"Section {page_num}" in text for text in page_sents)


def test_bad_files_return_expected_status_without_raising(fixtures):
    cfg = _cfg()
    expected = [
        ("zero_byte.pdf", "UNREADABLE", "empty_file"),
        ("corrupt.pdf", "UNREADABLE", "corrupt"),
        ("corrupt_sig.pdf", "UNREADABLE", "corrupt"),
        ("encrypted.pdf", "UNREADABLE", "encrypted"),
        ("encrypted.docx", "UNREADABLE", "encrypted"),
        ("image_only.pdf", "INSUFFICIENT_CONTENT", "no_text_layer"),
        ("silent.mp4", "INSUFFICIENT_CONTENT", "no_speech"),
        ("no_audio.mp4", "UNREADABLE", "no_audio"),
        ("unsupported.xyz", "UNSUPPORTED", "unsupported_type"),
    ]
    for name, status, reason in expected:
        doc = extract(fixtures / name, name, cfg)
        assert doc.status == status, f"{name}: got {doc.status}"
        assert doc.status_reason == reason, f"{name}: got {doc.status_reason}"


def test_uppercase_extension_and_nested_same_filename(tmp_path):
    (tmp_path / "team_a").mkdir()
    (tmp_path / "team_b").mkdir()
    _make_docx_with_table(tmp_path / "team_a" / "report.DOCX")
    _make_docx_with_table(tmp_path / "team_b" / "report.docx")

    files = list_files(str(tmp_path))
    ids = [p.relative_to(tmp_path).as_posix() for p in files]
    assert ids == ["team_a/report.DOCX", "team_b/report.docx"]

    cfg = _cfg()
    cfg["asr"]["cache_dir"] = str(tmp_path / "cache")
    reports = run(str(tmp_path), str(tmp_path / "out"), cfg, str(tmp_path / "no_ref"), dump=True)
    assert [r["document_id"] for r in reports] == ids
    assert all(r["status"] == "OK" for r in reports)
    dump_files = sorted(p.name for p in (tmp_path / "out" / "dump").glob("*.json"))
    assert len(dump_files) == 2


def test_chunks_never_exceed_256_tokens_including_special_tokens():
    embedder = HashingEmbedder()
    doc = Document("long.txt", "text")
    # Single 500-word sentence with no internal periods, plus uneven long words in the tail.
    head = " ".join(["ok"] * 120)
    tail = " ".join(["transformation"] * 180)
    doc.blocks = [Block(f"{head} {tail} " + " ".join(f"word{i}" for i in range(200)), Location(paragraph=1))]
    split_sentences(doc, embedder.count_tokens, max_tokens=220)
    assert all(embedder.count_tokens(s.text) <= 220 for s in doc.sentences)
    chunk_list = chunks(doc, embedder.count_tokens, limit=220, overlap=30)
    assert len(chunk_list) >= 2
    for indices in chunk_list:
        text = " ".join(doc.sentences[i].text for i in indices)
        assert embedder.count_tokens(text) + 2 <= 256


def test_video_sentences_have_increasing_timestamps(tmp_path, monkeypatch):
    mp4 = tmp_path / "speech.mp4"
    _make_video(mp4, with_audio=True, silent=False)
    spoken = [
        ("First", 0.0, 0.3), ("sentence", 0.3, 0.7), ("ends", 0.7, 1.0), ("here.", 1.0, 1.3),
        ("Second", 1.5, 1.8), ("sentence", 1.8, 2.2), ("follows", 2.2, 2.6), ("later.", 2.6, 3.0),
        ("Third", 3.2, 3.5), ("sentence", 3.5, 3.9), ("finishes", 3.9, 4.3), ("now.", 4.3, 4.7),
    ]
    monkeypatch.setattr(video, "_transcribe", lambda audio, cfg: [list(w) for w in spoken])
    cfg = _cfg()
    cfg["asr"]["cache_dir"] = str(tmp_path / "cache")
    doc = extract(mp4, "speech.mp4", cfg)
    assert doc.status == "OK"
    split_sentences(doc, HashingEmbedder().count_tokens, max_tokens=220)
    assert len(doc.sentences) == 3
    starts = [s.location.start_s for s in doc.sentences]
    ends = [s.location.end_s for s in doc.sentences]
    assert starts == sorted(starts) and len(set(starts)) == 3
    assert ends == sorted(ends) and len(set(ends)) == 3
    assert all(a < b for a, b in zip(starts, ends))


def test_normalization_ligatures_quotes_and_hyphens():
    raw = "\ufb01nance\u2019s \u201coperat-\ning\u201d   margin\u00ad."
    assert normalize_text(raw) == 'finance\'s "operating" margin.'


def test_dump_flag_writes_blocks_sentences_and_chunks(fixtures, tmp_path):
    cfg = _cfg()
    cfg["asr"]["cache_dir"] = str(tmp_path / "cache")
    docs = [
        extract(fixtures / "multipage.pdf", "multipage.pdf", cfg),
        extract(fixtures / "zero_byte.pdf", "zero_byte.pdf", cfg),
    ]
    split_sentences(docs[0], HashingEmbedder().count_tokens, max_tokens=220)
    dump_dir = tmp_path / "dump"
    dump_documents(docs, dump_dir, HashingEmbedder().count_tokens, cfg["segmentation"])

    ok_dump = json.loads((dump_dir / "multipage.pdf.json").read_text(encoding="utf-8"))
    assert ok_dump["status"] == "OK"
    assert len(ok_dump["blocks"]) >= 4
    assert len(ok_dump["sentences"]) >= 4
    assert len(ok_dump["chunks"]) >= 1
    assert ok_dump["chunks"][0]["n_tokens"] <= 220

    bad_dump = json.loads((dump_dir / "zero_byte.pdf.json").read_text(encoding="utf-8"))
    assert bad_dump["status"] == "UNREADABLE"
    assert bad_dump["status_reason"] == "empty_file"
    assert bad_dump["sentences"] == []
    assert bad_dump["chunks"] == []


def test_pdf_wide_margin_headers_narrow_body_and_two_page_rejoin(tmp_path):
    # US Letter (792 pt): 1-inch-deep running header (~9.1%) + narrow body text starting at 36 pt.
    wide_pdf = tmp_path / "wide_header.pdf"
    pdf = pymupdf.open()
    for page_num in range(1, 3):
        page = pdf.new_page(width=612, height=792)
        page.insert_text((72, 72), "University Strategy Review", fontsize=10)
        page.insert_text((72, 720), f"Page {page_num} of 2", fontsize=10)
        if page_num == 1:
            body = "The analysis tracks regional warehouse utilization across"
        else:
            body = "twelve coastal depots during peak winter shipping months."
        page.insert_textbox(pymupdf.Rect(72, 120, 540, 220), body, fontsize=11)
    pdf.save(str(wide_pdf))
    pdf.close()

    doc = extract(wide_pdf, "wide_header.pdf", _cfg())
    assert doc.status == "OK"
    joined = " ".join(b.text for b in doc.blocks)
    assert "University Strategy Review" not in joined
    assert "Page 1 of 2" not in joined
    assert "Page 2 of 2" not in joined
    split_sentences(doc, HashingEmbedder().count_tokens, max_tokens=220)
    assert len(doc.sentences) == 1
    assert "across twelve coastal depots" in doc.sentences[0].text

    # Narrow 0.5-inch margin body paragraph touching the top 12% band must be preserved.
    narrow_pdf = tmp_path / "narrow_margin.pdf"
    pdf = pymupdf.open()
    for page_num in range(1, 4):
        page = pdf.new_page(width=612, height=792)
        body = (
            f"Unique page {page_num} opening paragraph starts close to the top edge "
            "and spans several lines down the page so it must never be stripped "
            "as a running header even when margins are very tight."
        )
        page.insert_textbox(pymupdf.Rect(36, 30, 576, 320), body, fontsize=11)
    pdf.save(str(narrow_pdf))
    pdf.close()

    narrow_doc = extract(narrow_pdf, "narrow_margin.pdf", _cfg())
    assert narrow_doc.status == "OK"
    assert len(narrow_doc.blocks) == 3
    for page_num in range(1, 4):
        assert any(f"Unique page {page_num}" in b.text for b in narrow_doc.blocks)


def test_docx_ignores_word_headers_footers_and_keeps_nested_table_and_hyperlink(tmp_path):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "formatted.docx"
    doc = docx.Document()
    section = doc.sections[0]
    section.header.paragraphs[0].text = "Confidential Header Text"
    section.footer.paragraphs[0].text = "Footer Page Info"

    para = doc.add_paragraph("Reference report: ")
    rel_id = para.part.relate_to(
        "https://example.org/report",
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    text_el = OxmlElement("w:t")
    text_el.text = "Annual Logistics Outlook"
    run.append(text_el)
    hyperlink.append(run)
    para._p.append(hyperlink)

    outer = doc.add_table(rows=1, cols=1)
    nested = outer.cell(0, 0).add_table(rows=1, cols=1)
    nested.cell(0, 0).text = "Nested table finding inside outer cell."
    doc.save(str(path))

    extracted = extract(path, "formatted.docx", _cfg())
    assert extracted.status == "OK"
    joined = "\n".join(b.text for b in extracted.blocks)
    assert "Confidential Header Text" not in joined
    assert "Footer Page Info" not in joined
    assert "Annual Logistics Outlook" in joined
    assert "Nested table finding inside outer cell." in joined

