"""Two passes: ingest everything, then mark templates, index and score."""
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Callable, List, Optional

from .detection.ai import AIDetector
from .detection.matcher import Corpus, match_document
from .detection.templates import mark_templates
from .extractors.router import extract, list_files
from .index.embedder import build_embedder
from .models import Document
from .processing.segment import chunks as build_chunks, split_sentences
from .reporting.reports import _safe, write_all
from .scoring import build_report, empty_report

log = logging.getLogger(__name__)


def _load(folder, cfg, embedder):
    docs = []
    for path in list_files(folder):
        doc_id = path.relative_to(folder).as_posix()
        log.info("reading %s", doc_id)
        doc = extract(path, doc_id, cfg)
        if doc.status == "OK":
            try:
                split_sentences(doc, embedder.count_tokens, cfg["segmentation"]["chunk_tokens"])
            except Exception as error:
                doc.fail("UNREADABLE", "internal_error", str(error))
        else:
            log.warning("%s: %s (%s)", doc_id, doc.status, doc.status_reason)
        docs.append(doc)
    return docs


def dump_documents(docs: List[Document], dump_dir: Path,
                   count_tokens: Callable[[str], int], seg_cfg: dict) -> None:
    """Write each document's extracted blocks, sentences and chunks to JSON."""
    dump_dir.mkdir(parents=True, exist_ok=True)
    for doc in docs:
        doc_chunks = []
        if doc.status == "OK":
            for indices in build_chunks(doc, count_tokens, seg_cfg["chunk_tokens"],
                                        seg_cfg["chunk_overlap"]):
                text = " ".join(doc.sentences[i].text for i in indices)
                doc_chunks.append({
                    "sentence_indices": list(indices),
                    "n_tokens": count_tokens(text),
                    "text": text,
                })
        payload = {
            "doc_id": doc.doc_id,
            "modality": doc.modality,
            "sha256": doc.sha256,
            "status": doc.status,
            "status_reason": doc.status_reason,
            "warnings": doc.warnings,
            "blocks": [
                {"text": b.text, "kind": b.kind, "location": asdict(b.location)}
                for b in doc.blocks
            ],
            "sentences": [
                {
                    "index": s.index,
                    "text": s.text,
                    "n_words": s.n_words,
                    "is_template": s.is_template,
                    "is_reference": s.is_reference,
                    "location": asdict(s.location),
                }
                for s in doc.sentences
            ],
            "chunks": doc_chunks,
        }
        target = dump_dir / f"{_safe(doc.doc_id)}.json"
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(input_dir: str, output_dir: str, cfg: dict, reference_dir: str = "reference_corpus",
        template_path: Optional[str] = None, dump: bool = False) -> list:
    embedder = build_embedder(cfg["embedding"])
    docs = _load(input_dir, cfg, embedder)
    if not docs:
        raise SystemExit(f"No files found in {input_dir}")
    if dump:
        dump_documents(docs, Path(output_dir) / "dump", embedder.count_tokens, cfg["segmentation"])
    readable = [d for d in docs if d.status == "OK"]

    template_text, template_sentences = None, []
    if template_path:
        template_text = Path(template_path).read_text(encoding="utf-8")
        template_sentences = [s.strip() for s in template_text.split(".") if len(s.split()) >= 6]
    mark_templates(readable, cfg["templates"], template_text, embedder, template_sentences)

    peers, refs, titles = Corpus(embedder, cfg), Corpus(embedder, cfg), {}
    for doc in readable:
        if sum(s.n_words for s in doc.sentences if s.eligible) < cfg["limits"]["min_eligible_words"]:
            doc.fail("INSUFFICIENT_CONTENT", "too_short")
        else:
            peers.add(doc)
    if Path(reference_dir).is_dir():
        for doc in _load(reference_dir, cfg, embedder):
            if doc.status == "OK" and doc.modality != "unknown":
                refs.add(doc)
        sources = Path(reference_dir) / "sources.json"
        if sources.exists():
            titles = json.loads(sources.read_text(encoding="utf-8"))
    if not refs.docs:
        log.warning("reference corpus is empty: external similarity will be 0")

    detector, reports = AIDetector(cfg["ai"]), []
    for doc in docs:
        if doc.status != "OK":
            reports.append(empty_report(doc))
            continue
        try:
            eligible = [" ".join(doc.sentences[i].text for i in c) for c in peers.chunks[doc.doc_id]]
            ai = detector.score(eligible, doc.modality == "video")
            reports.append(build_report(
                doc, match_document(doc, peers, peers), match_document(doc, peers, refs),
                peers, refs, titles, ai, cfg))
            if not refs.docs:
                reports[-1]["warnings"].append("reference corpus is empty")
        except Exception as error:
            log.exception("%s failed", doc.doc_id)
            reports.append(empty_report(doc.fail("UNREADABLE", "internal_error", str(error))))
    write_all(reports, output_dir)
    return reports
