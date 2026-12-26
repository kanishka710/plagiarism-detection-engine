"""DOCX text in document order, including tables and text boxes (no page numbers exist)."""
import docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from ..models import Block, Document, Location


def _walk(element, parent, in_table=False):
    for child in element.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent), in_table
        elif child.tag == qn("w:tbl"):
            seen = set()  # merged cells repeat the same element
            for row in Table(child, parent).rows:
                for cell in row.cells:
                    if cell._tc not in seen:
                        seen.add(cell._tc)
                        yield from _walk(cell._tc, parent, True)
        elif child.tag == qn("w:sdt"):  # content controls
            for content in child.iterchildren(qn("w:sdtContent")):
                yield from _walk(content, parent, in_table)


def extract_docx(path: str, doc: Document) -> Document:
    source = docx.Document(path)
    heading, number = None, 0
    for paragraph, in_table in _walk(source.element.body, source._body):
        text = paragraph.text.strip()
        if not text:
            continue
        number += 1
        style = paragraph.style.name if paragraph.style is not None else ""
        kind = "heading" if style.startswith(("Heading", "Title")) else (
            "table" if in_table else "paragraph")
        if kind == "heading":
            heading = text
        doc.blocks.append(Block(text, Location(paragraph=number, heading=heading), kind))
    boxed = set()
    for box in source.element.body.iter(qn("w:txbxContent")):
        text = " ".join(t.text or "" for t in box.iter(qn("w:t"))).strip()
        if text and text not in boxed:
            boxed.add(text)
            number += 1
            doc.blocks.append(Block(text, Location(paragraph=number), "table"))
    return doc
