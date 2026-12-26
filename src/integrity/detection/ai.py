"""Advisory AI-text likelihood: classifier score plus a separate burstiness value."""
import logging
import re
from typing import List

import numpy as np

log = logging.getLogger(__name__)


class AIDetector:
    def __init__(self, cfg):
        self.cfg, self.model, self.error = cfg, None, None
        if cfg["model"] == "none":
            self.error = "classifier disabled in config"
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
            self.model = AutoModelForSequenceClassification.from_pretrained(cfg["model"]).eval()
        except Exception as error:
            self.error = f"classifier unavailable: {error}"
            log.warning(self.error)

    def _classify(self, texts: List[str]) -> List[float]:
        import torch
        scores = []
        for text in texts:
            inputs = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**inputs).logits[0]
            if logits.numel() == 1:
                scores.append(float(torch.sigmoid(logits)[0]))
            else:
                scores.append(float(torch.softmax(logits, -1)[self.cfg["ai_label_index"]]))
        return scores

    def score(self, text_chunks: List[str], is_transcript: bool) -> dict:
        lengths = [len(s.split()) for c in text_chunks for s in re.split(r"(?<=[.!?])\s+", c) if s]
        words = sum(len(c.split()) for c in text_chunks)
        result = {"classifier_score": None, "burstiness": None, "confidence": "low",
                  "method": None, "note": "advisory only", "probability": None}
        if words < self.cfg["min_words"]:
            result["note"] = "insufficient_text"
            return result
        burstiness = float(np.std(lengths) / np.mean(lengths))
        heuristic = float(np.clip((0.7 - burstiness) / 0.5, 0, 1) * 100)
        result["burstiness"] = round(burstiness, 2)
        if self.model is None:
            result.update(method="burstiness heuristic", probability=round(heuristic, 1),
                          note=self.error)
            return result
        weights = [len(c.split()) for c in text_chunks]
        value = round(float(np.average(self._classify(text_chunks), weights=weights)) * 100, 1)
        sure = (not is_transcript and words >= self.cfg["low_confidence_words"]
                and abs(value - heuristic) <= 50)
        result.update(classifier_score=value, probability=value, method=self.cfg["model"],
                      confidence="medium" if sure else "low")
        return result
