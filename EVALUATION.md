# Evaluation

All numbers in this document come directly from scripts in this repository. No metrics are estimated or manually adjusted.

## 1. Environment & Reproduction

- Python `3.12.6`, managed with `uv` (`pyproject.toml` + `uv.lock`).
- Hardware: CPU only (`HF_HUB_OFFLINE=1` after model download).
- Models:
  - Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384-d, 256 word-piece limit)
  - ASR: `faster-whisper` `base.en` (`compute_type=int8`, `vad_filter=True`, `temperature=0`)
  - AI detector (configured): `Hello-SimpleAI/chatgpt-detector-roberta` (`id2label={0: 'Human', 1: 'ChatGPT'}`)
  - AI detector (also benchmarked): `Oxidane/tmr-ai-text-detector` (`id2label={0: 'human', 1: 'ai'}`)

Every table below can be regenerated with:

```powershell
uv run python evaluation/calibrate.py
uv run python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
uv run python evaluation/evaluate.py reports sample_submissions/dataset_manifest.json
uv run python evaluation/run_ablations.py
uv run python evaluation/benchmark_ai.py
```

## 2. Dataset (`sample_submissions/` & `reference_corpus/`)

- **15 submissions** (6 PDF, 5 DOCX, 4 MP4):
  - `01.pdf`–`06.docx` carry a shared ~150-word case prompt (AI-generated synthetic case studies).
  - `07.pdf` copies 2 paragraphs from synthetic `ref_03.txt`.
  - `08.docx` is AI-generated; `09.pdf` is user-supplied human-written formal text (1 page, 152 words).
  - `10.docx` copies paragraph 2 of `02.pdf`.
  - `11.mp4` is a human voice recording reading paragraph 3 of `02.pdf` (34.0 s, RMS 0.0082).
  - `12.mp4` is a human voice recording of original spoken content (39.8 s, RMS 0.0087, 78 transcribed words).
  - `13.mp4` is silent (10.0 s, RMS 0.0000); `14.pdf` is 0 bytes.
  - `15.docx` is a Wikipedia excerpt (*Light-emitting diode*, CC-BY-SA-4.0) matched against `reference_corpus/ref_14.txt`.
- **14 reference articles** (`ref_01.txt`–`ref_10.txt` synthetic, `ref_11.txt`–`ref_14.txt` real Wikipedia CC-BY-SA-4.0 articles recorded in `reference_corpus/sources.json`).
- **Ground-truth positive pairs (4):** `01.pdf–04.docx` (`exact`), `05.docx–06.docx` (`paraphrase`), `02.pdf–10.docx` (`partial`), `02.pdf–11.mp4` (`cross_modal`).
- **External ground truth (2):** `07.pdf → ref_03.txt`, `15.docx → ref_14.txt`.

## 3. Held-Out Threshold Calibration (`evaluation/calibrate.py`)

Thresholds were selected strictly on 40 **held-out** sentence pairs in `evaluation/calibration_pairs.jsonl` (1 `exact`, 9 `near_exact`, 10 `paraphrase`, 10 `same_topic` hard negatives, 10 `unrelated` negatives), sharing no text with `sample_submissions/` or `reference_corpus/`.

| `tau` | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 0.56 | 0.94 | 0.85 | 0.89 |
| 0.58 | 0.94 | 0.75 | 0.83 |
| 0.60 | 0.93 | 0.70 | 0.80 |
| 0.62 | 0.93 | 0.65 | 0.76 |
| 0.64 | 0.93 | 0.65 | 0.76 |
| 0.66 | 0.93 | 0.65 | 0.76 |
| **0.68** | **1.00** | **0.60** | **0.75** |
| 0.70 | 1.00 | 0.55 | 0.71 |
| 0.72–0.84 | 1.00 | 0.55 | 0.71 |
| 0.86–0.90 | 1.00 | 0.50 | 0.67 |

Category cosine distributions (`all-MiniLM-L6-v2`):

| Category | `n` | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: |
| `exact` | 1 | 1.000 | 1.000 | 1.000 |
| `near_exact` | 9 | 0.903 | 0.967 | 0.997 |
| `paraphrase` | 10 | 0.464 | 0.590 | 0.843 |
| `same_topic` | 10 | 0.157 | 0.297 | 0.663 |
| `unrelated` | 10 | -0.104 | 0.047 | 0.167 |

- **Chosen values in `config.yaml`:** `tau_sentence: 0.68`, `tau_window: 0.68`, `recall: 0.65`, `tau_floor: 0.65`.
- **Rationale:** `0.68` is the lowest threshold maintaining `1.00` precision across all 20 held-out negatives (strictly above the highest negative cosine of `0.663`), improving held-out recall from `0.55` (at default `0.80`) to `0.60` and F1 from `0.71` to `0.75`. `recall` was lowered from `0.70` to `0.65` so candidate retrieval does not filter out pairs between `0.65` and `0.70`.

## 4. Sample Dataset Results (`evaluation/evaluate.py`)

### 4.1 Pair-level confusion matrix (78 unordered readable pairs)

| Config | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated default (`tau=0.80, recall=0.70`) | 3 | 0 | 1 | 74 | 1.00 | 0.75 | 0.86 |
| **Calibrated (`tau=0.68, recall=0.65`)** | **4** | **0** | **0** | **74** | **1.00** | **1.00** | **1.00** |

The single miss at the uncalibrated default (`0.80`) was the heavily reworded paraphrase pair `05.docx ↔ 06.docx`.

### 4.2 Passage-level word precision / recall (calibrated config)

| Pair / Source | Type | Precision | Recall | Matched | Planted | Flagged |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `01.pdf ↔ 04.docx` | `exact` | 0.95 | 1.00 | 153 | 153 | 161 |
| `05.docx ↔ 06.docx` | `paraphrase` | 0.76 | 0.41 | 64 | 158 | 84 |
| `02.pdf ↔ 10.docx` | `partial` | 1.00 | 1.00 | 70 | 70 | 70 |
| `02.pdf ↔ 11.mp4` | `cross_modal` | 1.00 | 1.00 | 79 | 79 | 79 |
| `07.pdf → ref_03.txt` | `external` | 0.89 | 1.00 | 127 | 127 | 143 |
| `15.docx → ref_14.txt` | `external` | 0.75 | 1.00 | 226 | 226 | 300 |
| **Micro-overall** | — | **0.86** | **0.88** | **719** | **813** | **837** |

Notes on non-1.00 passage precision:
- `01.pdf ↔ 04.docx` (`P=0.95`): window matching also included the 8-word heading sentence *"Original Analysis A: Harborline Grocery Urban Delivery Reset."* (cosine `0.664`).
- `07.pdf → ref_03.txt` (`P=0.89`): flagged an additional 15-word summary sentence (*"Combining modest peak differentials with clear pricing caps..."*, cosine `0.699`) that genuinely summarizes `ref_03.txt`.
- `15.docx → ref_14.txt` (`P=0.75`): `planted_text` in the manifest recorded the 4 prose paragraphs, while the detector also caught the copied *Advantages* and *Disadvantages* bullet lists from the same Wikipedia article.

### 4.3 Scenarios S1–S5 (calibrated config)

| Scenario | Result | Key evidence |
| --- | --- | --- |
| **S1** Cross-modal (`11.mp4 ↔ 02.pdf`) | **PASS** | `NEAR_VERBATIM`, cosine `0.893`, chunk `0.728`, 5-gram `0.47`, Jaccard `0.77`, Levenshtein `0.94`, `00:00:00 - 00:00:33` ↔ `page 1` |
| **S2** Paraphrase (`06.docx ↔ 05.docx`) | **PASS** | 3 `PARAPHRASED` matches: cosine `0.689` / `0.685` / `0.685`, **5-gram `0.0`**, Jaccard `0.14–0.16`, Levenshtein `0.30–0.38` |
| **S3** Corrupt / silent (`13.mp4`, `14.pdf`) | **PASS** | `no_speech` and `empty_file` → `NOT_EVALUATED`, all scores `null` |
| **S4** Shared prompt (`01`, `02`, `03`) | **PASS** | `0.0%` overlap among the trio; all 6 prompt sentences listed under `discounted_passages` |
| **S5** Batch summary | **PASS** | All 15/15 files present in `reports/summary.md` and pairwise matrix |

### 4.4 Ad-hoc Large-PDF Stress Test (not committed)

To stress-test real-world formatting and scale outside the committed synthetic dataset, the calibrated pipeline was also run locally on two independently formatted course-notes PDFs added temporarily to `sample_submissions/` and **removed prior to submission** (so these numbers are not reproduced by the default repo command):

- `Web_Mining_Easy_Notes.pdf`: **33 pages, 11,800 words** (0 images)
- `WebIntelligence_Notes_English.pdf`: **63 pages, 16,797 words** (0 images)

Observed results (17-file batch + 14 reference articles, CPU offline mode):

| File | Risk | Peer % | External % | AI % | Matched source |
| --- | --- | ---: | ---: | ---: | --- |
| `Web_Mining_Easy_Notes.pdf` | `HIGH` | `46.9%` | `0.0%` | `4.4%` (`medium`) | `WebIntelligence_Notes_English.pdf` only |
| `WebIntelligence_Notes_English.pdf` | `HIGH` | `41.2%` | `0.0%` | `5.3%` (`medium`) | `Web_Mining_Easy_Notes.pdf` only |

- **Zero cross-talk:** All 100 other non-matching pairs stayed `0.0%` (`TN=100, FN=0`). All 4 committed manifest pairs, micro passage P/R (`0.86 / 0.88`), and **S1–S5 (5/5 PASS)** remained unchanged. (`evaluate.py` logged `FP=1` only because this ad-hoc pair is not in `dataset_manifest.json`.)
- **Real paraphrase examples caught:** Reworded versions of the same PageRank worked example (cosine `0.931`, 5-gram `0.45`), Goal Types table (`0.844`, 5-gram `0.03`), Web Mining timeline (`0.866`, 5-gram `0.05`), `requests`/`BeautifulSoup` snippet (`0.812`, 5-gram `0.24`), Segmentation example (`0.773`, 5-gram `0.08`), Random Surfer explanation (`0.768`, 5-gram `0.02`), and A/B test hypothesis (`0.750`, 5-gram `0.06`).
- **Observed CPU latency:** Total runtime rose to **`5m 12s`** on CPU, dominated by sequential RoBERTa AI-detector inference across the two large PDFs — empirical confirmation of why production deployments need batched GPU workers for AI classification (alongside ASR).

## 5. AI-Detection Evaluation (`evaluation/benchmark_ai.py`)

Benchmarked on `evaluation/ai_samples/` (`n = 8`: 4 AI-generated texts + 4 human/public-domain excerpts) plus user-supplied `sample_submissions/09.pdf` (`n = 9` total; threshold `50%`). All sample authorship labels are recorded in `evaluation/ai_samples/sources.json`.

| Sample | Truth | `Oxidane/tmr-ai-text-detector` | `Hello-SimpleAI/chatgpt-detector-roberta` | Burstiness |
| --- | --- | ---: | ---: | ---: |
| `ai_01.txt` | AI | 98.4% (`medium`) | 0.1% (`low`) | 0.32 |
| `ai_02.txt` | AI | 97.9% (`medium`) | 0.3% (`low`) | 0.37 |
| `ai_03.txt` | AI | 98.2% (`low`) | 97.7% (`low`) | 0.61 |
| `ai_04.txt` | AI | 98.2% (`medium`) | 0.0% (`low`) | 0.26 |
| `human_02.txt` (Eisenhower, 1961 PD) | Human | 98.3% (`medium`) | 5.2% (`low`) | 0.35 |
| `human_03.txt` (user notes) | Human | 97.9% (`low`) | 0.0% (`medium`) | 0.57 |
| `human_04.txt` (FDR, 1933 PD) | Human | 96.6% (`low`) | 0.0% (`medium`) | 0.68 |
| `human_05.txt` (Wikipedia SCM) | Human | 97.7% (`medium`) | 0.1% (`low`) | 0.33 |
| `sample_09.pdf` (user technical text) | Human | 86.9% (`low`) | 0.0% (`medium`) | 0.71 |
| **Confusion (`@50%`)** | — | `TP=4, FP=5, FN=0, TN=0` | `TP=1, FP=0, FN=3, TN=5` | — |
| **Inference time (9 docs, CPU)** | — | `2.31s` (`0.26s/doc`) | `2.28s` (`0.25s/doc`) | — |

- **Model selected:** `Hello-SimpleAI/chatgpt-detector-roberta` (precision `1.00`, recall `0.25` on this small sample). It avoided all false accusations against real human prose, whereas `Oxidane/tmr-ai-text-detector` flagged all 5 human samples in `benchmark_ai.py` (though it did score `15.docx` Wikipedia LED text at `37.9%` in the full pipeline). Both models confirm why the AI score is **strictly advisory** and can never alone produce `HIGH` risk.
- **Deferred candidate:** `desklib/ai-text-detector-v1.01` (DeBERTa-v3-large, ~1.7 GB) uses a custom `MeanPooling` + single-logit linear head (`nn.Linear(hidden_size, 1)`) and is not a drop-in `AutoModelForSequenceClassification` swap under `src/integrity/detection/ai.py`; it was documented and deferred rather than integrated.
- **Small sample caveat:** `n = 9` is too small for general accuracy claims; metrics are reported purely to justify the conservative advisory configuration.

## 6. Ablation Study (`evaluation/run_ablations.py`)

Each ablation changes one value relative to the calibrated `config.yaml` (AI model disabled during ablations to avoid redundant RoBERTa passes):

| Variant | Config Change | Pair P / R / F1 (`FP`, `FN`) | Passage Micro P / R | S4 |
| --- | --- | --- | --- | --- |
| `baseline_calibrated` | none | **1.00 / 1.00 / 1.00** (0, 0) | 0.86 / 0.88 | PASS |
| `no_templates` | `templates.min_docs: 999` | 0.24 / 1.00 / 0.38 (**13**, 0) | 0.66 / 0.91 | **FAIL** |
| `no_window_matching` | `matching.tau_window: 1.01` | 1.00 / 1.00 / 1.00 (0, 0) | 0.87 / 0.88 | PASS |
| `no_exact_lexical` | `matching.exact_containment: 1.01` | 1.00 / 1.00 / 1.00 (0, 0) | 0.86 / 0.88 | PASS |

Takeaways:
- **Template discounting is essential:** disabling it caused 13 false-positive pairs across the 6 prompt-sharing documents and dropped pair precision from `1.00` to `0.24`.
- **Window matching trade-off:** at `tau_sentence = 0.68`, disabling window matching removed the single extra 8-word heading match on `01.pdf ↔ 04.docx` (`P=0.95 → 1.00`). It remains useful when individual sentence cosines sit below `tau_sentence` while a 3-sentence context matches above `tau_window`.
- **Exact lexical rule:** numeric metrics were unchanged because exact copies already had cosine `1.0`, **but** disabling it downgraded both copied sections in `04.docx` from `EXACT_COPY` to `NEAR_VERBATIM` (and would miss verbatim copies if an embedder underrated niche jargon).

## 7. Observed Failures & Fixes / Mitigations

1. **S2 heavy paraphrase missed at default `tau = 0.80` (`05.docx ↔ 06.docx`)**
   - *Observed:* At the uncalibrated `0.80` threshold, `05.docx ↔ 06.docx` scored `0.0%` (`FN=1`). Raw sentence cosines peaked at `0.689`, `0.685`, `0.685` (5-gram `0.0`), while the same-topic hard negative `01.pdf ↔ 03.pdf` peaked at `0.592`.
   - *Cause:* Aggressive synonym substitution and sentence reordering pushed `all-MiniLM-L6-v2` sentence cosines below `0.80`, and `recall: 0.70` blocked them from even appearing in `possible_matches`.
   - *Fix:* Calibrated `tau_sentence` and `tau_window` to `0.68` (with `recall: 0.65`) strictly on held-out pairs (`evaluation/calibration_pairs.jsonl`). S2 now passes (`19.9%` coverage, 3 `PARAPHRASED` matches) with `0` false positives. Remaining limitation: passage word recall on `05.docx ↔ 06.docx` is `0.41` because the remaining reworded sentences score below `0.68`.

2. **AI detector false positives vs. missed modern LLM text**
   - *Observed:* `Oxidane/tmr-ai-text-detector` flagged 5/5 human samples in `benchmark_ai.py` (`86.9%–98.3%`), including formal public-domain speeches and user-written technical text (`09.pdf`). Conversely, `Hello-SimpleAI/chatgpt-detector-roberta` had `0` false positives but missed 3/4 newer LLM texts (`0.0%–0.3%`).
   - *Cause:* Domain and generator shift — `chatgpt-detector-roberta` was trained on early HC3 Q&A data, while `Oxidane` over-fired on formal structured prose.
   - *Fix:* Switched `config.yaml` to `Hello-SimpleAI/chatgpt-detector-roberta` to avoid false accusations, reported burstiness separately to downgrade disagreeing confidence, and kept the `PRD.md` §9 cap ensuring AI probability alone can never trigger `HIGH` risk.

3. **Real-world Whisper `base.en` ASR errors (`11.mp4` and `12.mp4`)**
   - *Observed:* On the human voice recordings, Whisper transcribed *"template balancing with integrated prior-authorization checks"* as *"tampered balancing with integrated pyroquare or transition checks"* (`11.mp4`), *"Worse, rigid off-site scripts"* as *"words, rigid offset scripts"*, and *"contracted by 4.2%"* / *"Tier-2"* / *"18 days"* as *"is contacted by 4 .2%"* / *"2 -year"* / *"18 per days"* (`12.mp4`).
   - *Impact & mitigation:* Dense embeddings absorbed the ASR noise on `11.mp4` cleanly (cosine `0.893`, `NEAR_VERBATIM`, 100% word recall against `02.pdf`). Improving transcript quality further would require a larger Whisper model (e.g., `small.en`) or GPU inference at higher compute cost.

4. **PDF line-wrap splits on uppercase acronyms & wide-margin running headers (`01.pdf`, `09.pdf`)**
   - *Observed:* Originally `01.pdf` (2 pages) leaked its running header `"Case Competition Submission"` because `pdf.py` only checked `len(pages) >= 3`, and `09.pdf`'s footer page number `5` sat at 10.8% from the bottom (outside the original 8% band). In addition, `09.pdf` split lines wrapped right before uppercase acronyms (`"APIs"`, `"Error Rates (WER)."`).
   - *Fix:* Updated `src/integrity/extractors/pdf.py` to `MARGIN = 0.12`, full-block-in-band checks, `MAX_RUNNING_CHARS = 120`, and 2-page repeated edge-block stripping; `01.pdf` and `09.pdf` headers/footers now strip cleanly and `01.pdf`'s cross-page sentence rejoins. The uppercase-acronym wrap split in `09.pdf` remains a documented minor quirk.

## 8. Embedding Model & Vector Index Trade-off

- **Embedding model (`sentence-transformers/all-MiniLM-L6-v2`):**
  - *Why chosen:* Lightweight (~22M parameters, 384-d), fast CPU encoding, named in the assignment brief, strong lexical/semantic balance for exact and near-verbatim/cross-modal matching.
  - *Trade-off:* Truncates at 256 word pieces (handled by 220-token sentence-aligned chunks and per-sentence encoding), and yields modest cosine separation (`0.59–0.75`) on heavily restructured paraphrases. A larger encoder (e.g., `BAAI/bge-small-en-v1.5` or `bge-base-en-v1.5`) or cross-encoder reranker could raise paraphrase recall at higher CPU latency and memory cost (not downloaded/ablation-tested in this run).
- **Vector index (`FAISS IndexFlatIP`):**
  - *Why chosen:* Exact cosine similarity on L2-normalized vectors, zero index-tuning hyperparameters, deterministic results, trivial memory footprint for 15–1,000 documents (well under 10 MB).
  - *Trade-off:* `O(N)` scan per query does not scale to 10,000+ submissions (~3M sentence + window vectors, ~4.6 GB raw float32). At production scale, swap to an approximate index (`HNSW` in Qdrant/Milvus) with window-only recall and int8 quantization, as detailed in `README.md`.
