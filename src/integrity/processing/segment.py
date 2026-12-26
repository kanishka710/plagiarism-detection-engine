"""Blocks -> sentences with locations; sentences -> windows and chunks."""
import re
from typing import Callable, List, Tuple

import pysbd

from ..models import Document, Location, Sentence
from .normalize import normalize_text

_SPLITTER = pysbd.Segmenter(language="en", clean=False)
_REFERENCE_HEADINGS = {"references", "bibliography", "works cited"}


def _groups(doc: Document):
    """Join blocks that belong to one run of text (all transcript words, or a paragraph
    split across pages). Returns [(text, [(start, end, location)], is_reference)]."""
    groups, in_refs, previous = [], False, None
    for block in doc.blocks:
        text = normalize_text(block.text)
        if not text:
            continue
        if text.lower().rstrip(":") in _REFERENCE_HEADINGS:
            in_refs = True
        continues = previous is not None and (
            (block.kind == "transcript" and previous == "transcript")
            or (block.kind == previous == "paragraph" and text[0].islower()
                and not re.search(r"[.!?:\"']$", groups[-1][0])))
        if continues:
            joined, spans, ref = groups[-1]
            start = len(joined) + 1
            spans.append((start, start + len(text), block.location))
            groups[-1] = (f"{joined} {text}", spans, ref)
        else:
            groups.append((text, [(0, len(text), block.location)], in_refs))
        previous = block.kind
    return groups


def split_sentences(doc: Document, count_tokens: Callable[[str], int], max_tokens: int) -> None:
    """Fill doc.sentences. Over-long sentences are cut so the embedder never truncates."""
    sentences: List[Sentence] = []
    for text, spans, is_ref in _groups(doc):
        cursor = 0
        for raw in _SPLITTER.segment(text):
            piece = raw.strip()
            if not piece:
                continue
            start = text.find(piece, cursor)
            start = cursor if start < 0 else start
            end = cursor = start + len(piece)
            location = Location.merge([loc for a, b, loc in spans if a < end and b > start])
            words = piece.split()
            pos = 0
            while pos < len(words):
                size = len(words) - pos
                while size > 1 and count_tokens(" ".join(words[pos:pos + size])) > max_tokens:
                    size = max(1, int(size * 0.8)) if size > 20 else size - 1
                part = words[pos:pos + size]
                sentences.append(Sentence(len(sentences), " ".join(part), location,
                                          len(part), is_reference=is_ref))
                pos += size
    doc.sentences = sentences


def windows(doc: Document, size: int) -> List[Tuple[int, ...]]:
    """Sliding windows (stride 1) over eligible sentence indices."""
    ids = [s.index for s in doc.sentences if s.eligible]
    if not ids:
        return []
    return [tuple(ids[i:i + size]) for i in range(max(len(ids) - size + 1, 1))]


def chunks(doc: Document, count_tokens: Callable[[str], int], limit: int,
           overlap: int) -> List[Tuple[int, ...]]:
    """Token-bounded chunks of whole sentences. Used as context and for chunk similarity."""
    ids = [s.index for s in doc.sentences if s.eligible]
    sizes = {i: count_tokens(doc.sentences[i].text) for i in ids}
    result, current, total = [], [], 0
    for i in ids:
        if current and total + sizes[i] > limit:
            result.append(tuple(current))
            carry, carried = [], 0
            for j in reversed(current):
                if carried + sizes[j] > overlap or carried + sizes[j] + sizes[i] > limit:
                    break
                carry.insert(0, j)
                carried += sizes[j]
            current, total = carry, carried
        current.append(i)
        total += sizes[i]
    if current:
        result.append(tuple(current))
    return result
