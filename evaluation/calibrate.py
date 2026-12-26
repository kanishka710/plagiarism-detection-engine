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
print("tau   precision recall")
for step in range(60, 91, 2):
    tau = step / 100
    predicted = scores >= tau
    tp = sum(bool(x) and p["label"] == 1 for x, p in zip(predicted, pairs))
    positives = sum(p["label"] == 1 for p in pairs)
    print(f"{tau:.2f}  {tp / max(predicted.sum(), 1):.2f}      {tp / max(positives, 1):.2f}")
