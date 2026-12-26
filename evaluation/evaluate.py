"""Score reports/ against dataset_manifest.json: pair-level, passage-level, S1-S5, and optional AI.

Usage:
  uv run python evaluation/evaluate.py reports sample_submissions/dataset_manifest.json
"""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integrity.processing.normalize import lexical_tokens  # noqa: E402
from integrity.reporting.reports import _safe  # noqa: E402


def _word_overlap_counts(planted_texts, flagged_texts):
    planted = Counter(t for s in planted_texts for t in lexical_tokens(s))
    flagged = Counter(t for s in flagged_texts for t in lexical_tokens(s))
    matched = sum((planted & flagged).values())
    return matched, sum(planted.values()), sum(flagged.values())


def _load_report(report_dir: Path, doc_id: str) -> dict:
    return json.loads((report_dir / f"{_safe(doc_id)}.json").read_text(encoding="utf-8"))


def _pair_metrics(summary: dict, manifest: dict) -> dict:
    truth = {frozenset((p["a"], p["b"])) for p in manifest["pairs"]}

    def linked(a, b):
        hit = summary[a]["matches"].get(b, {})
        return hit.get("coverage", 0) >= 5 or hit.get("words", 0) >= 25

    ids = sorted(i for i, r in summary.items() if r["status"] == "OK")
    cells = {"TP": [], "FP": [], "FN": [], "TN": []}
    for a, b in itertools.combinations(ids, 2):
        predicted, actual = linked(a, b) or linked(b, a), frozenset((a, b)) in truth
        cells[("T" if predicted == actual else "F") + ("P" if predicted else "N")].append((a, b))
    tp, fp, fn = len(cells["TP"]), len(cells["FP"]), len(cells["FN"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print("=== Pair-level evaluation ===")
    print({k: len(v) for k, v in cells.items()})
    print(f"precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}")
    print("false positives:", cells["FP"], "\nfalse negatives:", cells["FN"])
    for item in manifest["files"]:
        got = summary.get(item["file"], {}).get("status", "MISSING")
        if got != item["expected_status"]:
            print(f"status mismatch {item['file']}: expected {item['expected_status']}, got {got}")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": len(cells["TN"]),
            "precision": precision, "recall": recall, "f1": f1, "cells": cells}


def _passage_metrics(report_dir: Path, manifest: dict) -> None:
    print("\n=== Passage-level word precision / recall ===")
    tot_m = tot_p = tot_f = 0

    for pair in manifest["pairs"]:
        a, b = pair["a"], pair["b"]
        planted = pair.get("planted_text", [])
        if not planted:
            continue
        rep_a = _load_report(report_dir, a)
        matches_b = [m for m in rep_a["peer_matches"] + rep_a["multimodal_matches"]
                     if m["matched_file"] == b]
        flagged = [m["query_passage"] for m in matches_b]
        # For paraphrases the manifest stores sentences from `a`; measure against `a`'s query_passage.
        matched_w, planted_w, flagged_w = _word_overlap_counts(planted, flagged)
        prec = matched_w / flagged_w if flagged_w else 0.0
        rec = matched_w / planted_w if planted_w else 0.0
        print(f"  {a} <-> {b} ({pair['type']:11s}): P={prec:.2f} R={rec:.2f} "
              f"(matched={matched_w} planted={planted_w} flagged={flagged_w})")
        tot_m += matched_w
        tot_p += planted_w
        tot_f += flagged_w

    for ext in manifest.get("external", []):
        doc_id, ref = ext["file"], ext["reference"]
        planted = ext.get("planted_text", [])
        if not planted:
            continue
        rep = _load_report(report_dir, doc_id)
        flagged = [m["query_passage"] for m in rep["external_matches"] if m["matched_file"] == ref]
        matched_w, planted_w, flagged_w = _word_overlap_counts(planted, flagged)
        prec = matched_w / flagged_w if flagged_w else 0.0
        rec = matched_w / planted_w if planted_w else 0.0
        print(f"  {doc_id} -> {ref:10s} (external   ): P={prec:.2f} R={rec:.2f} "
              f"(matched={matched_w} planted={planted_w} flagged={flagged_w})")
        tot_m += matched_w
        tot_p += planted_w
        tot_f += flagged_w

    overall_p = tot_m / tot_f if tot_f else 0.0
    overall_r = tot_m / tot_p if tot_p else 0.0
    print(f"  Micro-overall: P={overall_p:.2f} R={overall_r:.2f} "
          f"(matched={tot_m} planted={tot_p} flagged={tot_f})")


def _scenario_checks(report_dir: Path, summary: dict, manifest: dict) -> None:
    print("\n=== Scenarios S1-S5 ===")
    rep11 = _load_report(report_dir, "11.mp4")
    s1 = any(
        m["matched_file"] == "02.pdf"
        and m["location"]["query_timestamp"]
        and m["location"]["matched_page"]
        for m in rep11["multimodal_matches"]
    )
    rep06 = _load_report(report_dir, "06.docx")
    s2 = any(
        m["matched_file"] == "05.docx"
        and m["match_type"] == "PARAPHRASED"
        and m["lexical_overlap"]["ngram_containment"] < 0.3
        for m in rep06["peer_matches"]
    )
    s3 = all(summary.get(f, {}).get("risk") == "NOT_EVALUATED" for f in ("13.mp4", "14.pdf"))
    s4 = all(
        not summary[a]["matches"].get(b)
        for a, b in itertools.combinations(("01.pdf", "02.pdf", "03.pdf"), 2)
    )
    expected_files = {item["file"] for item in manifest["files"]}
    s5 = expected_files.issubset(summary.keys())
    for name, passed, detail in (
        ("S1 Cross-modal (11.mp4 <-> 02.pdf)", s1, "timestamp & page present"),
        ("S2 Paraphrase (06.docx <-> 05.docx)", s2, "PARAPHRASED, 5-gram < 0.3"),
        ("S3 Bad/empty (13.mp4, 14.pdf)", s3, "NOT_EVALUATED"),
        ("S4 Shared prompt (01, 02, 03)", s4, "0 matches among trio"),
        ("S5 Batch summary", s5, f"{len(summary)}/{len(expected_files)} files present"),
    ):
        print(f"  [{'PASS' if passed else 'FAIL'}] {name} ({detail})")


def main(report_dir_str: str, manifest_path: str) -> None:
    report_dir = Path(report_dir_str)
    summary = {r["document_id"]: r for r in
               json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))}
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    _pair_metrics(summary, manifest)
    _passage_metrics(report_dir, manifest)
    _scenario_checks(report_dir, summary, manifest)


if __name__ == "__main__":
    main(*sys.argv[1:3])
