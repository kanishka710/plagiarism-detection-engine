"""PDF text with page numbers; repeated headers and footers removed."""
import re
from collections import Counter

import pymupdf

from ..models import Block, Document, Location

MARGIN = 0.12
PAGE_NUM_MARGIN = 0.10
MAX_RUNNING_CHARS = 120


def _key(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.split()).lower())


def extract_pdf(path: str, doc: Document) -> Document:
    with pymupdf.open(path, filetype="pdf") as pdf:
        if pdf.needs_pass:
            return doc.fail("UNREADABLE", "encrypted")
        pages = []
        for page in pdf:
            height = page.rect.height
            blocks = [b for b in page.get_text("blocks", sort=True) if b[6] == 0 and b[4].strip()]
            pages.append([
                (
                    b[4],
                    # Require the whole block to sit inside the margin band so body
                    # paragraphs touching narrow margins are not mistaken for headers.
                    b[3] < height * MARGIN or b[1] > height * (1 - MARGIN),
                    b[3] < height * PAGE_NUM_MARGIN or b[1] > height * (1 - PAGE_NUM_MARGIN),
                )
                for b in blocks
            ])
    repeated = Counter(
        k for p in pages for k in {_key(t) for t, in_band, _ in p if in_band}
    )
    n_pages = len(pages)
    for number, blocks in enumerate(pages, start=1):
        for text, in_band, in_page_num_band in blocks:
            key = _key(text)
            page_number = (
                in_page_num_band
                and re.fullmatch(r"\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*", text, re.I)
            )
            short_margin_block = in_band and len(key) <= MAX_RUNNING_CHARS
            running = short_margin_block and (
                (n_pages >= 3 and repeated[key] >= 0.6 * n_pages)
                or (n_pages == 2 and repeated[key] == 2)
            )
            if page_number or running:
                continue
            doc.blocks.append(Block(text, Location(page=number)))
    if sum(len(b.text.strip()) for b in doc.blocks) < 20 * max(n_pages, 1):
        return doc.fail("INSUFFICIENT_CONTENT", "no_text_layer")
    return doc
