"""MP4 -> timestamped words. Checks audio exists before loading Whisper."""
import json
from functools import lru_cache
from pathlib import Path

import av
import numpy as np

from ..models import Block, Document, Location


@lru_cache(maxsize=1)
def _model(name: str, compute_type: str):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device="cpu", compute_type=compute_type)


def _audio(path: str):
    """16 kHz mono float32, or None when the container has no audio stream."""
    with av.open(path) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        frames = []
        for frame in container.decode(container.streams.audio[0]):
            frames += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        frames += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)


def _transcribe(audio, cfg):
    segments, _ = _model(cfg["model"], cfg["compute_type"]).transcribe(
        audio, beam_size=5, temperature=0.0, vad_filter=True, word_timestamps=True,
        condition_on_previous_text=False, language="en")
    words = []
    for seg in segments:
        if (seg.no_speech_prob > cfg["no_speech_threshold"]
                and seg.avg_logprob < cfg["logprob_threshold"]):
            continue  # likely hallucination on noise
        words += [[w.word.strip(), float(w.start), float(w.end)] for w in seg.words or []]
    return words


def extract_video(path: str, doc: Document, cfg) -> Document:
    audio = _audio(path)
    if audio is None:
        return doc.fail("UNREADABLE", "no_audio")
    if audio.size == 0 or float(np.sqrt(np.mean(audio ** 2))) < cfg["silence_rms"]:
        return doc.fail("INSUFFICIENT_CONTENT", "no_speech", "audio track is silent")
    cache = Path(cfg["cache_dir"]) / f"{doc.sha256}-{cfg['model']}.json"
    if cache.exists():
        words = json.loads(cache.read_text(encoding="utf-8"))
    else:
        words = _transcribe(audio, cfg)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(words), encoding="utf-8")
    if len(words) < 5:
        return doc.fail("INSUFFICIENT_CONTENT", "no_speech")
    doc.blocks = [Block(w, Location(start_s=a, end_s=b), "transcript") for w, a, b in words]
    return doc
