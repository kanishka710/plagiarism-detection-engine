"""Score reports/summary.json against the manifest.

python evaluation/evaluate.py reports sample_submissions/dataset_manifest.json
"""
import itertools
import json
import sys
from pathlib import Path


def main(report_dir: str, manifest_path: str) -> None:
    summary = {r["document_id"]: r for r in
               json.loads((Path(report_dir) / "summary.json").read_text(encoding="utf-8"))}
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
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
    print({k: len(v) for k, v in cells.items()})
    print(f"precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}")
    print("false positives:", cells["FP"], "\nfalse negatives:", cells["FN"])
    for item in manifest["files"]:
        got = summary.get(item["file"], {}).get("status", "MISSING")
        if got != item["expected_status"]:
            print(f"status mismatch {item['file']}: expected {item['expected_status']}, got {got}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
