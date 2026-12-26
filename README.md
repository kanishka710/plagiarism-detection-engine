# Multimodal Submission Integrity & Plagiarism Detection Engine

A CPU-friendly, offline-capable Python CLI that ingests mixed **PDF**, **DOCX**, and **MP4** submissions, detects exact, near-verbatim, paraphrased, cross-modal, and external-reference overlap, estimates advisory AI-generated likelihood, and emits explainable JSON and Markdown audit reports.

> Tested on **Python 3.12.6** (Windows) with `uv`. Code uses `typing.Optional` / `typing.List` style syntax for Python 3.9+ compatibility, though Python 3.9 itself has not yet been executed in this environment.

---

## Quick Start

### 1. Install dependencies (`uv`)

```bash
uv sync
```

### 2. Download open-source models (once, requires internet)

```bash
uv run python scripts/download_models.py
```

This downloads:
- `sentence-transformers/all-MiniLM-L6-v2` (dense sentence/window/chunk embeddings)
- `Systran/faster-whisper-base.en` (local speech-to-text, `int8` CPU)
- `Hello-SimpleAI/chatgpt-detector-roberta` (advisory AI-text classifier; `id2label={0: 'Human', 1: 'ChatGPT'}`)

### 3. Run on the sample dataset

```bash
uv run python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

### 4. Run on any folder of your own files

```bash
uv run python run_integrity_check.py --input_dir ./my_submissions --output_dir ./my_reports
```

To force fully offline execution after models are cached:

```powershell
# Windows PowerShell
$env:HF_HUB_OFFLINE = "1"
uv run --offline --no-sync python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

```bash
# Linux / macOS
HF_HUB_OFFLINE=1 uv run --offline --no-sync python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

### CLI Options

| Flag | Description |
| --- | --- |
| `--input_dir` | Folder of submissions (walked recursively in sorted order) |
| `--output_dir` | Destination folder for JSON, Markdown, and `summary.*` reports |
| `--reference_dir` | External reference corpus folder (default: `./reference_corpus`) |
| `--template` | Optional `.txt` file containing a known shared prompt |
| `--config` | Path to YAML configuration (default: `./config.yaml`) |
| `--dump` | Write extracted blocks, sentences, and chunks to `<output_dir>/dump/` |
| `--verbose` | Enable `INFO` logging |

Per-file failures (zero-byte, corrupt, encrypted, image-only, silent, no-audio, unsupported extension) are recorded as `NOT_EVALUATED` with `null` scores and exit `0`. A missing/empty `--input_dir` or unreadable `--config` exits non-zero.

---

## Architecture

```mermaid
flowchart TD
  A[input_dir] --> B[Router]
  B --> C1[PDF extractor]
  B --> C2[DOCX extractor]
  B --> C3[Video extractor]
  B --> X[Failed: status and reason]
  C1 --> D[Normalizer]
  C2 --> D
  C3 --> D
  D --> E[Segmenter: sentences, windows, chunks]
  E --> F[Template detector]
  F --> G[Embedder: all-MiniLM-L6-v2]
  G --> H1[Peer FAISS IndexFlatIP]
  R[reference_corpus] --> H2[Reference FAISS IndexFlatIP]
  H1 --> I[Matcher: recall, align, verify, merge]
  H2 --> I
  I --> J[Scorer and risk rating]
  K[AI estimator: advisory] --> J
  J --> L[JSON, Markdown, summary]
  X --> L
```

The pipeline runs in **two passes**: ingest every file first, then detect shared templates, build indexes, match, and score. Outputs are deterministic and independent of file order.

### Repository Layout

```text
run_integrity_check.py      CLI entry point
config.yaml                 All tunable thresholds and model IDs
pyproject.toml / uv.lock    uv project definition and lockfile
src/integrity/
  config.py  models.py  pipeline.py  scoring.py
  extractors/               router.py  pdf.py  docx.py  video.py
  processing/               normalize.py  segment.py
  index/                    embedder.py  vector_store.py
  detection/                templates.py  lexical.py  matcher.py  ai.py
  reporting/                reports.py
scripts/                    download_models.py  make_dataset.py
reference_corpus/           ref_01..ref_14.txt  sources.json
sample_submissions/         15 multi-format files  dataset_manifest.json
evaluation/                 calibration_pairs.jsonl  calibrate.py  evaluate.py
                            run_ablations.py  benchmark_ai.py  ai_samples/
tests/                      test_ingestion.py  test_matching.py
                            test_phase3.py  test_pipeline.py  fixtures/
EVALUATION.md               Metrics, ablations, failure analysis, trade-offs
```

---

## Methodology

1. **Multimodal ingestion (`extractors/`)**
   - **Router:** Case-insensitive extension check verified by file signature; ignores metadata files (`dataset_manifest.json`, `sources.json`, `desktop.ini`, `thumbs.db`). Zero-byte, corrupt, encrypted, image-only, silent, no-audio, and unsupported files return explicit status codes (`UNREADABLE`, `INSUFFICIENT_CONTENT`, `UNSUPPORTED`).
   - **PDF (`PyMuPDF`):** Reads text blocks in order; removes running headers/footers sitting wholly inside the top/bottom 12% margin band (`<= 120` chars, digit-normalized) for 2-page docs (repeated on both pages) and 3+ page docs (`>= 60%` of pages), plus standalone page numbers. Detects encrypted and image-only PDFs.
   - **DOCX (`python-docx`):** Walks the XML body in document order including tables, nested tables, merged-cell deduplication, content controls (`w:sdt`), hyperlinks, and text boxes (`w:txbxContent`). Native Word headers/footers live outside `document.body` and never leak. Tracks paragraph numbers and nearest heading (`page` is `null`).
   - **MP4 (`PyAV` + `faster-whisper`):** Verifies an audio stream exists (`no_audio`) and checks RMS energy (`no_speech`) before loading Whisper `base.en` (`int8`, `vad_filter=True`, `word_timestamps=True`, `temperature=0`, `condition_on_previous_text=False`). Caches transcripts by SHA-256 under `.cache/asr/`.

2. **Normalization & segmentation (`processing/`)**
   - NFKC normalization (expands ligatures), straight quotes, hyphenated line-break rejoining, and whitespace collapsing. For lexical checks, lowercases text, strips punctuation, normalizes `%`, and converts spoken number words (e.g., `"four point two percent"` → `"4.2 percent"`).
   - Splits into sentences (`pysbd`) while keeping page/paragraph/heading/timestamp ranges. Builds 3-sentence sliding windows (stride 1) for retrieval and token-bounded chunks (`<= 220` tokens, 30 overlap) for context and `chunk_similarity_score`.

3. **Template discounting (`detection/templates.py`)**
   - Deduplicates byte/content-identical submissions so a copy submitted 5 times is **not** mistaken for a template.
   - Discounts prompt-like runs of sentences whose 6-gram shingles appear in `>= max(4, ceil(0.2 × N))` distinct readable documents (starting in the first 30% of the document or matching citation patterns). Also supports explicit `--template`.

4. **Indexing & matching (`index/`, `detection/matcher.py`, `detection/lexical.py`)**
   - Embeds sentences, windows, and chunks with `all-MiniLM-L6-v2` (L2-normalized `float32`) into separate `FAISS IndexFlatIP` stores for peer submissions and the local reference corpus.
   - Self-exclusion filters by `doc_id` after over-fetching by the query document's own unit count.
   - Candidate recall combines top-`k` sentences, top-`k` 3-sentence windows, and shared word 5-grams. Pairs are verified sentence by sentence and labelled `EXACT_COPY`, `NEAR_VERBATIM`, `PARAPHRASED`, or `POSSIBLE` (not counted). Matches involving a video are placed in `multimodal_matches` with `HH:MM:SS - HH:MM:SS` timestamps.
   - Adjacent accepted pairs from the same source are merged into passages with 1-sentence context. If both a peer and a reference match a sentence (within `0.02` cosine), `shared_external_source` records the reference ID.

5. **Scoring, risk & advisory AI estimate (`scoring.py`, `detection/ai.py`)**
   - **Peer / External similarity %:** union of matched eligible words divided by total eligible words (excluding discounted template text and reference sections); capped at 100%.
   - **AI probability:** word-weighted classifier score across chunks with burstiness reported separately (`null` under 80 words, `low` confidence for transcripts, `< 150` words, or disagreeing burstiness).
   - **Risk rating:** `HIGH` (peer/external `>= 40%` or exact passage `>= 50` words), `MEDIUM` (peer/external `>= 15%`, exact passage `>= 25` words, or AI `>= 70%` with confidence not `low`), `LOW` otherwise, or `NOT_EVALUATED` when `status != "OK"`. **AI probability alone can never produce `HIGH` risk.**

---

## Configuration & Calibrated Thresholds (`config.yaml`)

| Section | Key | Value | Note |
| --- | --- | --- | --- |
| `embedding` | `model` | `sentence-transformers/all-MiniLM-L6-v2` | 384-d, 256 word-piece limit |
| `segmentation` | `window_sentences`, `chunk_tokens`, `chunk_overlap` | `3`, `220`, `30` | Sentence-aligned chunks |
| `asr` | `model`, `compute_type`, `silence_rms` | `base.en`, `int8`, `0.001` | Cached by SHA-256 |
| `matching` | `recall`, `tau_sentence`, `tau_window`, `tau_floor` | `0.65`, `0.68`, `0.68`, `0.65` | Calibrated on 40 held-out pairs |
| `matching` | `exact_containment`, `near_containment`, `min_sentence_words` | `0.8`, `0.3`, `8` | 5-gram containment rules |
| `templates` | `min_docs`, `min_doc_fraction`, `shingle_words`, `shingle_share` | `4`, `0.2`, `6`, `0.8` | Lexical-only auto-discount |
| `ai` | `model`, `ai_label_index`, `min_words`, `low_confidence_words` | `Hello-SimpleAI/chatgpt-detector-roberta`, `1`, `80`, `150` | Advisory only |
| `risk` | `high_pct`, `medium_pct`, `high_exact_words`, `medium_exact_words`, `ai_medium` | `40`, `15`, `50`, `25`, `70` | AI alone capped at `MEDIUM` |

---

## Evaluation Summary

See [EVALUATION.md](EVALUATION.md) for full tables, ablations, failure analysis, and model comparisons.

- **Held-out calibration (`n = 40`):** `tau = 0.68` achieved precision `1.00`, recall `0.60`, F1 `0.75` (strictly above max negative cosine `0.663`).
- **Sample dataset (`15` files, `78` readable pairs):**
  - Pair-level: **P=`1.00`, R=`1.00`, F1=`1.00`** (`TP=4, FP=0, FN=0, TN=74`).
  - Passage-level word micro-overall: **P=`0.86`, R=`0.88`**.
  - Scenarios S1–S5: **5/5 PASS** (including S1 real-voice cross-modal match `11.mp4 ↔ 02.pdf`, S2 `PARAPHRASED` match `06.docx ↔ 05.docx` with `5-gram = 0.0`, and S4 shared-prompt discounting).

### Running Tests & Evaluation Scripts

```bash
uv run pytest -q tests                        # 28 offline unit/integration tests
uv run python evaluation/calibrate.py         # Held-out threshold sweep
uv run python evaluation/evaluate.py reports sample_submissions/dataset_manifest.json
uv run python evaluation/run_ablations.py     # Template, window, exact-copy ablations
uv run python evaluation/benchmark_ai.py      # Oxidane vs. Hello-SimpleAI comparison
```

> On some Windows setups, pytest's `faulthandler` plugin can conflict with `faiss._swigfaiss` during collection; pass `-p no:faulthandler` if you encounter a Windows DLL initialization error.

---

## Assumptions

1. Overlap is symmetric; both documents are flagged because text similarity alone does not establish authorship order.
2. DOCX files have no fixed page layout, so DOCX locations report paragraph number and nearest heading (`page` is `null`).
3. Chunks target 220 word pieces (within the brief's 200–400 example range) because `all-MiniLM-L6-v2` truncates at 256 word pieces including special tokens.
4. External web search is simulated using a local reference corpus (`reference_corpus/` + `sources.json`).
5. English only; OCR for scanned image-only PDFs is out of scope.

---

## Known Limitations

- **Multi-column PDFs:** `PyMuPDF` `get_text("blocks", sort=True)` sorts vertically, so multi-column layouts can interleave column lines.
- **Line-wrap splits on acronyms:** PDF lines wrapping immediately before uppercase words/acronyms (e.g., `"APIs"`, `"Error Rates (WER)."`) may split a sentence in two.
- **ASR errors:** Whisper `base.en` makes transcription errors on real speech (observed on `11.mp4` and `12.mp4`); dense embeddings absorbed them on `11.mp4` (`cosine = 0.893`).
- **Heavy paraphrase recall:** Restructured, synonym-substituted paraphrases (`05.docx ↔ 06.docx`) are detected at pair level, but sentence-level word recall is `0.41`.
- **AI detection:** `Hello-SimpleAI/chatgpt-detector-roberta` avoids false positives on human prose (`0/5`) but misses newer LLM text (`1/4` recalled). `Oxidane/tmr-ai-text-detector` had high recall (`4/4`) but flagged `5/5` human samples in `benchmark_ai.py`. `desklib/ai-text-detector-v1.01` was evaluated on paper and deferred because its custom `MeanPooling` + single-logit head requires custom loading code and ~1.7 GB weights.
- **Copying rings vs. templates:** Four or more students copying the exact same opening paragraph can look like a shared prompt unless `--template` is passed explicitly.

---

## Scaling to 10,000 Submissions (Architecture Design)

### Sizing Estimates (with stated assumptions)

| Item | Chunks only | Sentences + windows (this design) |
| --- | --- | --- |
| Units per document | ~40 | ~300 (~150 sentences + ~150 windows) |
| Total vectors (10k docs) | 400,000 | 3,000,000 |
| Raw float32 memory (384-d) | ~0.6 GB | ~4.6 GB |
| All-pairs comparisons | ~8 × 10¹⁰ pairs | ~4.5 × 10¹² pairs |

HNSW graph overhead and payload metadata add to memory. To roughly halve index size, store **windows only** for coarse recall and fetch sentence vectors on demand for alignment, or apply `int8` scalar quantization.

### Production Pipeline

- **Storage & queueing:** Object storage (S3/GCS) → SHA-256 byte-duplicate check → async queues (Celery/Redis, SQS, or Kafka) with idempotent jobs, retries, dead-letter queue, and per-stage metrics.
- **Worker pools:** Separate CPU extraction workers (PDF/DOCX), GPU ASR workers (`faster-whisper`), and GPU embedding workers.
- **Near-duplicate pre-filtering:** MinHash + LSH runs *after* text extraction (before STT, only byte hashing is possible).
- **Vector database:** Partitioned Qdrant or Milvus with `HNSW` scoped by `competition_id` (replacing in-memory `FAISS IndexFlatIP`).
- **Prompt templates & late arrivals:** Register each competition's prompt template up front so early submissions are discounted accurately; queue affected prior submissions for re-scoring when late files arrive.
- **Likely bottleneck:** Speech-to-text dominates compute and latency. If one-third of 10,000 submissions were 5-minute videos (~280 audio hours), that represents roughly **9 GPU-hours** at ~30× real-time or **70–140 CPU-hours** at 2–4× real-time (assumed throughput; benchmark before provisioning).

---

## AI-Use Disclosure

- **Core code drafting:** The initial pipeline skeleton (`src/integrity/`, `run_integrity_check.py`, `scripts/`, `evaluation/calibrate.py`, `evaluation/evaluate.py`, `tests/test_pipeline.py`) was drafted with **Claude**.
- **Authorship honesty:** Synthetic case-study texts (`01`–`08`, `10`, `ref_01`–`ref_10`, `ai_01`–`ai_04`) and `evaluation/calibration_pairs.jsonl` are AI-generated and labelled `authorship: "ai"` / `synthetic: true` in their manifests. Human-written samples (`09.pdf`, `human_03.txt`), human voice recordings (`11.mp4`, `12.mp4`), public-domain excerpts (`human_02.txt`, `human_04.txt`), and Wikipedia articles (`15.docx`, `ref_11`–`ref_14`, `human_05.txt`, CC-BY-SA-4.0) are labelled honestly with source URLs and licenses.

---
