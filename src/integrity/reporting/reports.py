"""Write per-file JSON and Markdown, plus the batch summary."""
import json
import re
from pathlib import Path


def _safe(doc_id: str) -> str:
    return re.sub(r"[^\w.\-]", "_", doc_id.replace("/", "__").replace("\\", "__"))


def _where(loc: dict, side: str) -> str:
    if loc[f"{side}_timestamp"]:
        return loc[f"{side}_timestamp"]
    if loc[f"{side}_page"]:
        return f"page {loc[side + '_page']}"
    return f"paragraph {loc[side + '_paragraph']}"


def markdown(report: dict) -> str:
    scores = report["scores"]
    shown = {k: "not available" if v is None else f"{v}%" for k, v in scores.items()}
    lines = [f"# {report['document_id']}: {report['total_integrity_risk']}", "",
             f"Peer {shown['peer_similarity_percentage']} | "
             f"External {shown['external_similarity_percentage']} | "
             f"AI likelihood (advisory) {shown['ai_generated_probability']}", "",
             report["explanations"], ""]
    ai = report["ai_analysis"]
    if ai:
        lines += [f"AI estimate: confidence {ai['confidence']}, method {ai['method']}. {ai['note']}", ""]
    matches = report["multimodal_matches"] + report["peer_matches"] + report["external_matches"]
    for number, m in enumerate(matches, 1):
        lex, loc = m["lexical_overlap"], m["location"]
        lines += [f"## Match {number}: {m['matched_file']} ({m['match_type']})", "",
                  f"Cosine {m['similarity_score']}, chunk {m['chunk_similarity_score']}, "
                  f"5-gram {lex['ngram_containment']}, Jaccard {lex['jaccard']}, "
                  f"Levenshtein {lex['levenshtein_ratio']}", "",
                  f"**This file, {_where(loc, 'query')}:**", "", f"> {m['query_passage']}", "",
                  f"**Source, {_where(loc, 'matched')}:**", "", f"> {m['matched_passage']}", ""]
        if m.get("title"):
            lines += [f"Reference: {m['title']} {m.get('url', '')}", ""]
        if m["shared_external_source"]:
            lines += [f"Both may come from: {m['shared_external_source']}", ""]
    for title, items in (("Possible matches (not counted)",
                          [f"{p['matched_file']} ({p['cosine']}): {p['query_passage']}"
                           for p in report["possible_matches"]]),
                         ("Excluded shared template text", report["discounted_passages"]),
                         ("Warnings", report["warnings"])):
        if items:
            lines += [f"## {title}", ""] + [f"- {item}" for item in items] + [""]
    return "\n".join(lines)


def write_all(reports: list, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for report in reports:
        by_source = report.pop("coverage_by_source")
        name = _safe(report["document_id"])
        (out / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / f"{name}.md").write_text(markdown(report), encoding="utf-8")
        summary.append({"document_id": report["document_id"], "status": report["status"],
                        "reason": report["status_reason"], "risk": report["total_integrity_risk"],
                        "scores": report["scores"], "matches": by_source})
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ids = [r["document_id"] for r in summary if r["status"] == "OK"]
    lines = ["# Batch summary", "", "| File | Status | Risk | Peer % | External % | AI % |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in summary:
        s = [("-" if v is None else v) for v in row["scores"].values()]
        lines.append(f"| {row['document_id']} | {row['reason'] or row['status']} | {row['risk']} "
                     f"| {s[0]} | {s[1]} | {s[2]} |")
    lines += ["", "## Pairwise coverage (row file covered by column file, %)", "",
              "| File | " + " | ".join(ids) + " |", "|" + " --- |" * (len(ids) + 1)]
    for row in summary:
        if row["status"] == "OK":
            cells = [str(row["matches"].get(other, {}).get("coverage", "")) for other in ids]
            lines.append(f"| {row['document_id']} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
