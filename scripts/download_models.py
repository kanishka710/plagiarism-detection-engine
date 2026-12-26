"""Download every model once, and print the AI detector's labels for checking."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faster_whisper import WhisperModel  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from integrity.config import load_config  # noqa: E402

cfg = load_config(str(ROOT / "config.yaml"))
SentenceTransformer(cfg["embedding"]["model"])
WhisperModel(cfg["asr"]["model"], device="cpu", compute_type=cfg["asr"]["compute_type"])
name = cfg["ai"]["model"]
AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
print("AI labels:", model.config.id2label, "| config ai_label_index =", cfg["ai"]["ai_label_index"])
print("Verify on the model card which index means AI-generated.")
