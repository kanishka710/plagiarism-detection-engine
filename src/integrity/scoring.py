"""Merge sentence matches into passages, compute coverage and risk, build the report dict."""
from collections import Counter, defaultdict
from typing import List, Optional

from .detection.lexical import overlap_report
from .detection.matcher import Corpus
from .models import Document, Location, SentenceMatch


def timestamp(loc: Location) -> Optional[str]:
    if loc.start_s is None:
        return None
    def fmt(seconds):
        s = int(round(seconds))
        return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{fmt(loc.start_s)} - {fmt(loc.end_s)}"


def _passages(matches: List[SentenceMatch]):
    """Group matches from one source whose query and source sentences are adjacent."""
    by_source = defaultdict(list)
    for match in matches:
        by_source[match.source_id].append(match)
    for source_id, items in sorted(by_source.items()):
        group = []
        for match in sorted(items, key=lambda m: m.query_index):
            if group and not (match.query_index - group[-1].query_index == 1
                              and -1 <= match.source_index - group[-1].source_index <= 2):
                yield source_id, group
                group = []
            group.append(match)
        yield source_id, group


def _chunk_similarity(doc_id, q_ids, source_id, s_ids, own, sources) -> float:
    def pick(corpus, d, ids):
        overlaps = [len(set(c) & set(ids)) for c in corpus.chunks[d]]
        return corpus.chunk_vectors[d][overlaps.index(max(overlaps))]
    return round(float(pick(own, doc_id, q_ids) @ pick(sources, source_id, s_ids)), 3)


def describe(query: Document, source_id: str, group, own: Corpus, sources: Corpus) -> dict:
    source = sources.docs[source_id]
    q_ids = [m.query_index for m in group]
    s_ids = sorted({m.source_index for m in group})
    q_sents = [query.sentences[i] for i in q_ids]
    s_sents = [source.sentences[i] for i in s_ids]
    words = [s.n_words for s in q_sents]
    q_text = " ".join(s.text for s in q_sents)
    s_text = " ".join(s.text for s in s_sents)
    kinds = Counter()
    for match, n in zip(group, words):
        kinds[match.match_type] += n
    q_loc = Location.merge([s.location for s in q_sents])
    s_loc = Location.merge([s.location for s in s_sents])

    def context(doc, ids):
        return " ".join(s.text for s in doc.sentences[max(ids[0] - 1, 0):ids[-1] + 2])

    return {
        "matched_file": source_id,
        "similarity_score": round(sum(m.cosine * n for m, n in zip(group, words)) / sum(words), 3),
        "chunk_similarity_score": _chunk_similarity(query.doc_id, q_ids, source_id, s_ids,
                                                    own, sources),
        "match_type": kinds.most_common(1)[0][0],
        "cross_modal": "video" in (query.modality, source.modality),
        "lexical_overlap": overlap_report(q_text, s_text),
        "query_passage": q_text, "matched_passage": s_text,
        "query_context": context(query, q_ids), "matched_context": context(source, s_ids),
        "shared_external_source": None,
        "location": {"query_page": q_loc.page, "matched_page": s_loc.page,
                     "query_paragraph": q_loc.paragraph, "matched_paragraph": s_loc.paragraph,
                     "query_timestamp": timestamp(q_loc), "matched_timestamp": timestamp(s_loc)},
        "_query_ids": q_ids,
    }


def coverage(doc: Document, indices) -> float:
    total = sum(s.n_words for s in doc.sentences if s.eligible)
    hit = sum(doc.sentences[i].n_words for i in set(indices))
    return round(100.0 * hit / total, 1) if total else 0.0


def risk_level(peer: float, external: float, ai: dict, passages: list, cfg) -> str:
    exact = max((len(p["query_passage"].split()) for p in passages
                 if p["match_type"] == "EXACT_COPY"), default=0)
    if peer >= cfg["high_pct"] or external >= cfg["high_pct"] or exact >= cfg["high_exact_words"]:
        return "HIGH"
    ai_flag = (ai["probability"] or 0) >= cfg["ai_medium"] and ai["confidence"] != "low"
    if peer >= cfg["medium_pct"] or external >= cfg["medium_pct"] \
            or exact >= cfg["medium_exact_words"] or ai_flag:
        return "MEDIUM"
    return "LOW"


def empty_report(doc: Document) -> dict:
    """Unread files get null scores: never 0, never LOW."""
    return {
        "document_id": doc.doc_id, "status": doc.status, "status_reason": doc.status_reason,
        "total_integrity_risk": "NOT_EVALUATED",
        "scores": {"peer_similarity_percentage": None, "external_similarity_percentage": None,
                   "ai_generated_probability": None},
        "peer_matches": [], "multimodal_matches": [], "external_matches": [],
        "possible_matches": [], "discounted_passages": [], "ai_analysis": None,
        "explanations": f"This file was not evaluated: {doc.status_reason}. It has NOT been cleared.",
        "warnings": doc.warnings, "coverage_by_source": {},
    }


def build_report(doc, peer_matches, external_matches, peers, refs, ref_titles, ai, cfg) -> dict:
    report = empty_report(doc)
    counted = [m for m in peer_matches if m.counted]
    ext_counted = [m for m in external_matches if m.counted]
    peer_pct = coverage(doc, [m.query_index for m in counted])
    ext_pct = coverage(doc, [m.query_index for m in ext_counted])
    peer = [describe(doc, s, g, peers, peers) for s, g in _passages(counted)]
    external = [describe(doc, s, g, peers, refs) for s, g in _passages(ext_counted)]
    for passage in external:
        passage.update(ref_titles.get(passage["matched_file"], {}))
    for passage in peer:  # did both students copy the same outside source?
        for match in counted:
            for other in ext_counted:
                if (match.query_index in passage["_query_ids"] and other.query_index == match.query_index
                        and other.cosine >= match.cosine - 0.02):
                    passage["shared_external_source"] = other.source_id
    everything = sorted(peer + external, key=lambda p: -len(p["query_passage"]))
    for passage in everything:
        del passage["_query_ids"]
    peer.sort(key=lambda p: -len(p["query_passage"]))
    external.sort(key=lambda p: -len(p["query_passage"]))
    by_source = {s: {"coverage": coverage(doc, [m.query_index for m in counted if m.source_id == s]),
                     "words": sum(doc.sentences[m.query_index].n_words
                                  for m in counted if m.source_id == s)}
                 for s in sorted({m.source_id for m in counted})}
    report.update(
        total_integrity_risk=risk_level(peer_pct, ext_pct, ai, everything, cfg["risk"]),
        scores={"peer_similarity_percentage": peer_pct, "external_similarity_percentage": ext_pct,
                "ai_generated_probability": ai["probability"]},
        peer_matches=[p for p in peer if not p["cross_modal"]],
        multimodal_matches=[p for p in peer if p["cross_modal"]],
        external_matches=external,
        possible_matches=[{"matched_file": m.source_id, "cosine": round(m.cosine, 3),
                           "query_passage": doc.sentences[m.query_index].text}
                          for m in peer_matches if not m.counted][:10],
        discounted_passages=[s.text for s in doc.sentences if s.is_template],
        ai_analysis={k: v for k, v in ai.items() if k != "probability"},
        explanations=_explain(peer_pct, ext_pct, peer + external),
        coverage_by_source=by_source,
    )
    return report


def _explain(peer_pct, ext_pct, passages) -> str:
    text = (f"{peer_pct}% of eligible text overlaps with other submissions and "
            f"{ext_pct}% with reference sources.")
    if not passages:
        return text + " No counted matches."
    top = max(passages, key=lambda p: len(p["query_passage"]))
    loc = top["location"]
    where = loc["matched_timestamp"] or (
        f"page {loc['matched_page']}" if loc["matched_page"] else f"paragraph {loc['matched_paragraph']}")
    return (f"{text} Largest match: {top['matched_file']} ({top['match_type']}, {where}, "
            f"similarity {top['similarity_score']}). Overlap is mutual. "
            "This report does not show which author wrote the text first.")
