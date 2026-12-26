"""Pick an extractor. extract() never raises: failures become a status and reason."""
import hashlib
import logging
from pathlib import Path
from typing import List

from ..models import Block, Document, Location
from .docx import extract_docx
from .pdf import extract_pdf
from .video import extract_video

log = logging.getLogger(__name__)
IGNORED = {"dataset_manifest.json", "sources.json", "desktop.ini", "thumbs.db"}


def list_files(folder: str) -> List[Path]:
    root = Path(folder)
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.name.lower() not in IGNORED
                  and not any(part.startswith((".", "~$")) for part in p.relative_to(root).parts))


def extract(path: Path, doc_id: str, cfg) -> Document:
    suffix = path.suffix.lower()
    modality = {".pdf": "pdf", ".docx": "docx", ".mp4": "video", ".txt": "text"}.get(suffix)
    doc = Document(doc_id, modality or "unknown")
    if modality is None:
        return doc.fail("UNSUPPORTED", "unsupported_type")
    try:
        data = path.read_bytes()
        if not data:
            return doc.fail("UNREADABLE", "empty_file")
        doc.sha256 = hashlib.sha256(data).hexdigest()
        if modality == "docx" and data[:4] == b"\xd0\xcf\x11\xe0":
            return doc.fail("UNREADABLE", "encrypted")
        valid = {"pdf": b"%PDF" in data[:1024], "docx": data[:2] == b"PK",
                 "video": data[4:8] == b"ftyp", "text": True}[modality]
        if not valid:
            return doc.fail("UNREADABLE", "corrupt", "file signature does not match extension")
        if modality == "pdf":
            return extract_pdf(str(path), doc)
        if modality == "docx":
            return extract_docx(str(path), doc)
        if modality == "video":
            return extract_video(str(path), doc, cfg["asr"])
        parts = data.decode("utf-8", errors="replace").split("\n\n")
        doc.blocks = [Block(t, Location(paragraph=i)) for i, t in enumerate(parts, 1) if t.strip()]
        return doc
    except Exception as error:  # one bad file must not stop the batch
        log.warning("%s: %s", doc_id, error)
        return doc.fail("UNREADABLE", "corrupt", f"{type(error).__name__}: {error}")
