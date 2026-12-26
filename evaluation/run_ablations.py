"""Run Phase 5 ablations from config.yaml copies (one change per run).

Usage:
  uv run python evaluation/run_ablations.py
"""
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config.yaml"
OUT_ROOT = ROOT / "reports" / "ablations"

ABLATIONS = [
    ("baseline_calibrated", []),
    ("no_templates", [("templates", "min_docs", 999)]),
    ("no_window_matching", [("matching", "tau_window", 1.01)]),
    ("no_exact_lexical", [("matching", "exact_containment", 1.01)]),
]


def main() -> None:
    base = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, changes in ABLATIONS:
            cfg = copy.deepcopy(base)
            for section, key, val in changes:
                cfg[section][key] = val
            # Disable AI model during ablations to avoid redundant RoBERTa passes;
            # matching/template/lexical metrics are independent of AI scoring.
            cfg["ai"]["model"] = "none"
            cfg_file = Path(tmp) / f"{name}.yaml"
            cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            out_dir = OUT_ROOT / name
            print(f"\n================ {name} ================", flush=True)
            subprocess.run(
                [sys.executable, str(ROOT / "run_integrity_check.py"),
                 "--input_dir", str(ROOT / "sample_submissions"),
                 "--output_dir", str(out_dir),
                 "--config", str(cfg_file)],
                check=True,
            )
            subprocess.run(
                [sys.executable, str(ROOT / "evaluation" / "evaluate.py"),
                 str(out_dir), str(ROOT / "sample_submissions" / "dataset_manifest.json")],
                check=True,
            )


if __name__ == "__main__":
    main()
