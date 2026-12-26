"""Sweep the sentence threshold on held-out pairs.

calibration_pairs.jsonl lines: {"a": "...", "b": "...", "label": 1}  (1 = same content)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integrity.config import load_config  # noqa: E402
from integrity.index.embedder import build_embedder  # noqa: E402

cfg = load_config(str(ROOT / "config.yaml"))
lines = (ROOT / "evaluation" / "calibration_pairs.jsonl").read_text(encoding="utf-8").splitlines()
pairs = [json.loads(line) for line in lines if line.strip()]
model = build_embedder(cfg["embedding"])
scores = (model.encode([p["a"] for p in pairs]) * model.encode([p["b"] for p in pairs])).sum(axis=1)
print("tau   precision recall f1")
positives = sum(p["label"] == 1 for p in pairs)
for step in range(56, 91, 2):
    tau = step / 100
    predicted = scores >= tau
    tp = sum(bool(x) and p["label"] == 1 for x, p in zip(predicted, pairs))
    prec = tp / max(int(predicted.sum()), 1)
    rec = tp / max(positives, 1)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    print(f"{tau:.2f}  {prec:.2f}      {rec:.2f}   {f1:.2f}")

kinds = sorted({p.get("kind", "unknown") for p in pairs})
if kinds != ["unknown"]:
    print("\nCategory cosine summary:")
    for kind in kinds:
        vals = sorted(float(s) for s, p in zip(scores, pairs) if p.get("kind") == kind)
        print(f"  {kind:12s} n={len(vals):2d}  min={vals[0]:.3f}  med={vals[len(vals) // 2]:.3f}  max={vals[-1]:.3f}")
    neg_max = max(float(s) for s, p in zip(scores, pairs) if p["label"] == 0)
    print(f"\nMax negative cosine: {neg_max:.3f}")
