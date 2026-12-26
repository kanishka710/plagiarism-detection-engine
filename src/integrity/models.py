"""Shared data types: every file format becomes these."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Location:
    page: Optional[int] = None
    paragraph: Optional[int] = None
    heading: Optional[str] = None
    start_s: Optional[float] = None
    end_s: Optional[float] = None

    @staticmethod
    def merge(items: List["Location"]) -> "Location":
        """First page/paragraph/heading, full time span."""
        def first(name):
            return next((getattr(i, name) for i in items if getattr(i, name) is not None), None)
        starts = [i.start_s for i in items if i.start_s is not None]
        ends = [i.end_s for i in items if i.end_s is not None]
        return Location(first("page"), first("paragraph"), first("heading"),
                        min(starts) if starts else None, max(ends) if ends else None)


@dataclass
class Block:
    text: str
    location: Location
    kind: str = "paragraph"  # paragraph | heading | table | transcript


@dataclass
class Sentence:
    index: int
    text: str
    location: Location
    n_words: int
    is_template: bool = False
    is_reference: bool = False

    @property
    def eligible(self) -> bool:
        return not (self.is_template or self.is_reference)


@dataclass
class Document:
    doc_id: str
    modality: str  # pdf | docx | video | text | unknown
    sha256: str = ""
    blocks: List[Block] = field(default_factory=list)
    status: str = "OK"
    status_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    sentences: List[Sentence] = field(default_factory=list)

    def fail(self, status: str, reason: str, detail: str = "") -> "Document":
        self.status, self.status_reason = status, reason
        if detail:
            self.warnings.append(detail)
        return self


@dataclass
class SentenceMatch:
    query_index: int
    source_id: str
    source_index: int
    cosine: float
    containment: float
    match_type: str  # EXACT_COPY | NEAR_VERBATIM | PARAPHRASED | POSSIBLE

    @property
    def counted(self) -> bool:
        return self.match_type != "POSSIBLE"
