"""Benchmark candidate Hugging Face AI-text detectors on evaluation/ai_samples/.

Usage:
  uv run python evaluation/benchmark_ai.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integrity.detection.ai import AIDetector  # noqa: E402

CANDIDATES = [
    {"model": "Oxidane/tmr-ai-text-detector", "ai_label_index": 1, "min_words": 80, "low_confidence_words": 150},
    {"model": "Hello-SimpleAI/chatgpt-detector-roberta", "ai_label_index": 1, "min_words": 80, "low_confidence_words": 150},
]
THRESHOLD = 50.0


def main() -> None:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    candidates = [c for c in CANDIDATES if not only or only.lower() in c["model"].lower()]
    samples_dir = ROOT / "evaluation" / "ai_samples"
    sources = json.loads((samples_dir / "sources.json").read_text(encoding="utf-8"))
    items = []
    for fname, meta in sorted(sources.items()):
        text = (samples_dir / fname).read_text(encoding="utf-8").strip()
        label = 1 if meta["authorship"] == "ai" else 0
        items.append((fname, label, meta["authorship"], text))

    # Also test user-supplied sample_submissions/09.pdf as a modern human technical note if present
    pdf09 = ROOT / "sample_submissions" / "09.pdf"
    if pdf09.exists():
        import pymupdf
        with pymupdf.open(str(pdf09)) as pdf:
            txt09 = " ".join(page.get_text() for page in pdf).strip()
        if len(txt09.split()) >= 80:
            items.append(("sample_09.pdf", 0, "human (user)", txt09))

    for cfg in candidates:
        t0 = time.perf_counter()
        detector = AIDetector(cfg)
        load_s = time.perf_counter() - t0
        if detector.model is None:
            print(f"\n=== {cfg['model']} FAILED: {detector.error} ===")
            continue
        print(f"\n=== {cfg['model']} (id2label={detector.model.config.id2label}, load={load_s:.2f}s) ===")
        tp = fp = fn = tn = 0
        t1 = time.perf_counter()
        for fname, label, authorship, text in items:
            res = detector.score([text], is_transcript=False)
            prob = res["probability"]
            pred = 1 if (prob is not None and prob >= THRESHOLD) else 0
            if label == 1 and pred == 1:
                tp += 1
            elif label == 0 and pred == 1:
                fp += 1
            elif label == 1 and pred == 0:
                fn += 1
            else:
                tn += 1
            print(
                f"  {fname:14s} truth={'AI' if label else 'H ':2s} ({authorship:13s}) "
                f"score={str(prob):>5s}% conf={res['confidence']:6s} burst={res['burstiness']}"
            )
        infer_s = time.perf_counter() - t1
        print(
            f"  Confusion (@{THRESHOLD:.0f}%): TP={tp} FP={fp} FN={fn} TN={tn} | "
            f"infer={infer_s:.2f}s ({infer_s / len(items):.2f}s/doc)"
        )


if __name__ == "__main__":
    main()
