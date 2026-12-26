# Pre-registration — DocGraph-VLM

Frozen: **2026-12-15**, before the first corruption run. Amended the same day,
before any corruption or seed run, to add the partial-pass rule (§3), the equal
tuning budget (§4a), the natural TAT-DQA OCR stress test (§6), and the scope-cut
order (§9b). Any later change is logged in §10 with date and reason.

The old draft's numbers (76.8 EM, 142M parameters, 12× speedup, PubTables,
Table-Bench) are **not** part of this plan and must never reappear. Every number
below comes from a logged run.

---

## 1. Questions

| id | question | role |
|---|---|---|
| RQ1 | On clean TAT-QA, does DocGraph differ from the text-only baseline? | control |
| RQ2 | When the serialized text loses row/column structure, does the layout graph recover it? | mechanism |
| RQ3 | When cell text is corrupted at a realistic OCR rate, does the image path recover it? | mechanism |
| RQ3b | On real TAT-DQA pages with real Tesseract OCR text, does the page layout graph still help? | natural stress |
| RQ4 | On real TAT-DQA pages (multiple tables + paragraphs), does a page layout graph help? | ecology |
| RQ5 | What is the accuracy/cost Pareto vs full text and a patch-token VLM? | cost |

RQ1 pilot (unseeded, step-5 code): **71.28 vs 72.06 official EM, McNemar
p = 0.411**. It is a tie and is reported as a tie. The final clean control is
rerun with `--seed` under v2; the pilot is kept only as a sanity check and is
not the paper's clean result.

## 2. Primary metric

**Official TAT-QA EM on dev**, produced by `09_official_eval.py` with
`tatqa_eval.py` pinned at `NExTplusplus/TAT-QA@870accc` (2024-12-09).
Secondary: official F1, scale score, per-type EM. The simplified scorer in
`04`/`07` is a training monitor only and never appears in the paper.

## 3. Primary condition — Gate 1

`--serialize flat`: both models are trained and evaluated with the same table
string, cells joined by spaces, no `|` and no newlines. Cell boxes, graph and
image are unchanged. This is the minimal manipulation that removes structure
from the text while keeping it available to the graph.

Runs: 3 seeds (0, 1, 2) per model at the frozen LR (§4a), everything else
identical to the measured clean run (`--epochs 2 --bs 2 --grad_accum 8
--no_grad_ckpt --eval_bs 16`).

**Gate 1 passes iff all of:**

1. mean ΔEM = DocGraph − baseline **≥ +3.00 pp** over the 3 seeds;
2. ΔEM **> 0 for each** of the 3 seeds;
3. per-seed McNemar exact **p < 0.05 in at least 2 of 3 seeds**. Holm across the
   three seeds: sort the p-values and reject in order at thresholds 0.0167,
   0.025, 0.05; require at least two rejections;
4. DocGraph mean EM **≥ 60.00** — a win by mutual collapse does not count.

### 3a. Partial outcomes — decided now, before the runs

| conditions met | reading | action |
|---|---|---|
| 4/4 | **PASS** | mechanism claim; proceed to W2/W3 |
| 3/4, missing only #3 | **CONDITIONAL** | one pre-registered escalation: run seeds 3 and 4 for both models at flat (5.0 GPU h), then test the **per-question majority vote across the 5 seeds**: a question counts as correct for a model if that model is correct in ≥ 3/5 seeds; exact McNemar on those majority outcomes. Escalated PASS iff majority-vote p < 0.025 (two-look Holm), mean ΔEM over 5 seeds ≥ +3.00, and ≥ 4/5 seeds positive. Otherwise downgrade to “directional, not confirmed”. |
| 3/4, missing #1 or #2 | **FAIL** | effect not large or not consistent; no escalation; efficiency + diagnostics |
| 3/4, missing #4 | **FAIL** | mutual collapse; check for a training bug, but no claim |
| ≤ 2/4 | **FAIL** | efficiency + diagnostic paper; no further architecture iterations on TAT-QA |

The escalation is the **only** permitted extra run after seeing Gate 1. No
further seeds may be added for any other reason; p-values are never recomputed
on a subset. If the escalation itself fails, the result is reported as a
negative/non-confirmed result.

If Gate 1 fails: the primary claim becomes the efficiency + diagnostic result.
No further architecture iterations on TAT-QA.

## 4a. Equal treatment and tuning budget

The baseline is a first-class system, not a strawman. To make “DocGraph wins”
mean “the graph helps”, both models get the same budget and the same prompt
content; DocGraph does **not** get extra tuning.

| item | baseline | DocGraph |
|---|---|---|
| prompt content | identical, enforced token-for-token by `08_check_cache.py` | identical |
| epochs | 2, fixed | 2, fixed |
| effective batch | 16 (2 × 8) | 16 (2 × 8) |
| LoRA rank | 16 | 16 |
| LR grid, dev only | {1e-4, 2e-4, 4e-4} | {1e-4, 2e-4, 4e-4}; `lr_egpre = lr` |
| graph-specific knobs | — | fixed at defaults (`lam_topo = lam_align = 0.1`); **not tuned** |
| early stopping | none | none |
| seed handling | `--seed` controls init, dropout, data order | same |

Selection rule: for each model separately, pick the LR with the highest official
dev EM at `structured`, seed 0, and freeze it for every condition and seed.
**All three grid points are run under v2 seed handling**; the earlier unseeded
2e-4 runs are pilots and are not used for selection, for the clean control, or in
the paper. If the winner is not 2e-4 for a model, that model's seed-0 run at the
frozen LR already exists from the sweep; only its seeds 1–2 need rerunning.
No condition ever mixes LRs across models.
Dev is therefore used for LR selection; the test split stays untouched until
the configuration is frozen (§9).

## 4b. Secondary conditions (reported, not gating)

| condition | seeds | note |
|---|---|---|
| clean (control) | 3 | final 3-seed run under v2; unseeded pilot: 72.06 vs 71.28 |
| shuffle (per-table row/cell permutation) | 2 | deterministic, same in both models |
| char noise, nominal 10% CER | 2 | confusable substitutions/deletions/insertions; achieved CER printed by `08_check_cache.py` on real dev cells |
| char noise, nominal 20% CER | 2 | same |
| real OCR (Tesseract on degraded renders) | 1 | after `11_ocr_calib.py` |
| TAT-DQA with real OCR text | 1 | natural stress test (§6); reported even if Gate 3 fails |
| ablations at flat: `--no_graph`, `--no_vision`, `--cell_mode replace` | 1 each | mechanism check |

All secondary results are reported as mean, range (and std where n ≥ 3) over
seeds. Every seed is listed in the appendix; no cherry-picking. Character noise
is a controlled mechanism probe; the natural stress test is the TAT-DQA OCR
condition in §6.

## 5. Method variants — Gate 2

- **V1 graph-biased attention**: additive bias on the decoder attention mask,
  one learned scalar per relation type, zero-bias must reproduce the
  add-embedding logits exactly.
- **V2 cell-level visual cross-attention**: cell text tokens attend to SigLIP
  patches inside their own box (a targeted fix for RQ3; the current 7×7 RoI
  vector may not preserve glyphs).

**Gate 2**: a variant replaces the add-embedding design only if it beats it by
**≥ +1.50 EM** at the primary condition, same 3-seed rule (mean, all seeds
positive, ≥2/3 McNemar p < 0.05). The variants are the first thing cut if time
slips (§9b); they never displace seeds or TAT-DQA.

## 6. Real documents — Gate 3

TAT-DQA (`next-tat/TAT-DQA`, CC-BY-4.0): page blocks + word boxes + QA are
provided; page images come from the PDFs in the same archive.

- Baseline: page blocks in reading order.
- DocGraph: page layout graph (table cells + paragraph blocks) + page image.
- Build: `12_parse_tatdqa.py` (cells from word boxes, tables from line blocks,
  paragraphs as nodes), `13_train_page.py`.

**Natural OCR stress test (RQ3b).** The clean TAT-DQA condition uses the
provided word text. The natural condition renders each page from the PDF
(PyMuPDF, 200 dpi), runs Tesseract once, and replaces the word text with the
**real OCR text** for both models while keeping the provided word boxes as the
layout. No synthetic noise is added. This is a genuine OCR-text test; because
the layout is still provided, it isolates OCR text errors and does **not**
measure OCR layout errors — that limitation is stated in the paper. It is
reported even if the clean Gate 3 fails. Achieved CER and token recall are
logged per page; pages with OCR CER > 0.50 are dropped and counted, not silently
repaired.

**Pipeline gate** (before any training): on 50 dev pages,
1. ≥ 95% of questions have every `block_mapping` block resolved;
2. ≥ 90% of span/multi-span answer strings appear in the parsed evidence;
3. ≥ 90% of table lines split into ≥ 2 cells.
Otherwise TAT-DQA is dropped and reported as future work.

**Result gate**: 2 seeds per model; DocGraph − baseline **≥ +3.00 EM** with both
seeds positive and McNemar p < 0.05. The OCR condition is a secondary result
with 1 seed per model; it is never used to overturn the clean gate.

## 7. Cost — Gate 4

Measure prefill latency (p50/p95, 200 samples, 20 warmup), peak GPU memory and
context tokens for: structured text, flat text, DocGraph, patch-token VLM
(SmolVLM-500M-Instruct, 512 px; Qwen2-VL-2B as an above-2B reference).

**Gate 4**: DocGraph is reported as an efficiency win only if it is
Pareto-better than the patch VLM: higher EM at lower latency, or equal EM at
≥ 2× lower latency.

## 8. Scale — Gate 5

Qwen2.5-1.5B: baseline + DocGraph, 3 seeds, primary condition + clean control.
SmolLM2-1.7B-Instruct (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, ungated)
baseline, identical prompt content, 1 seed. Llama-3.2-1B is not used: it is
gated and cannot be fetched reproducibly from every account.

"Best sub-2B" may be claimed only if we are above every external sub-2B model we
actually ran under the identical protocol. Otherwise the claim is "best under
our protocol".

## 9. Statistics and reporting

- mean ± std over seeds; every seed in the appendix.
- paired McNemar exact and paired bootstrap (10k resamples, seed 0, percentile CI).
- Holm correction across secondary conditions.
- LR selected on dev only (§4a); dev is the gate split, the **test split is
  evaluated once**, after the configuration is frozen, and is the unbiased
  estimate in the paper. Any dev-vs-test gap is reported, not hidden.
- `--serialize`, `--noise_cer` and `--train_frac` are applied identically to
  both models; the prompt gate checks every mode and noise level before training.
- every run writes `args.json`, the training log, and an eval JSON with `uid`.
- no number enters the paper unless it appears in those files.

## 9b. Scope-cut order (if the schedule slips)

Cut from the top, **never** the bold items:

1. V2 cell-visual cross-attention (j31–j34).
2. V1 graph-biased attention (j27–j30).
3. low-data study (j50–j55).
4. patch-token VLM fine-tune (j48); keep the latency/token benchmark (j49).
5. scale-up DocGraph seeds reduced from 3 to 1; keep baseline 3 seeds.
6. TAT-DQA OCR condition (keep clean TAT-DQA).

**Never cut:** 3 seeds at the primary flat condition, both clean controls,
2-seed clean TAT-DQA, the official scorer, the prompt gate, the LR fairness
sweep, or the once-only test evaluation.

## 9c. Phase J — local RTX 4070 7B reference (after test split only)

This phase is a **measured reference only**, not a gate and not a target. It
runs on the local RTX 4070 (16 GB, 2-day window) under **Ubuntu 24.04 Linux**
(native, or WSL2 Ubuntu 24.04 if the host boots Windows; native Windows is not
used). Exact Linux commands are in `RUN_PHASEJ.md`.

**Phase-order rule.** Phase J starts only after Phase I (the once-only test
evaluation) and all Kaggle work have finished. If the 2-day hardware window
does not fall after that point, Phase J is skipped and reported as not run; the
test split is never moved earlier and no Kaggle configuration is changed for
Phase J.

**Measurements (all from logged JSON files):**

1. **Probe**: Qwen2.5-7B-Instruct loaded in 4-bit NF4 (double quant, bf16
   compute) with LoRA rank 16 on q/k/v/o/gate/up/down, gradient checkpointing,
   bs 1 × grad_accum 16, max_ctx 900, frozen baseline LR. Run 2 warmup then 20
   timed optimizer steps on training data and a 20-sample greedy inference
   timing probe. Record parameters, tokens, sec/step, projected h/epoch, latency
   p50/p95, decode tokens/s, and peak VRAM (allocated and reserved).
2. **Zero-shot rows (always run, before QLoRA)**:
   - Qwen2.5-7B-Instruct, 4-bit, full dev, exact baseline prompt content
     (`structured`, paragraphs, same target finalization), labeled **zero-shot**.
   - Qwen2-VL-7B-Instruct, 4-bit, full dev on rendered table PNGs (paragraphs and
     question as text), labeled **zero-shot**; only if a 2-table smoke test fits
     in 16 GB at default processor resolution. If it OOMs, report “did not fit”
     with the log; no silent downscaling or alternate quantization.
3. **Conditional QLoRA fine-tune**: run only if the probe shows projected
   epoch time **< 12.0 h** and `2 × projected_epoch_hours + 3.0 h` fits in the
   remaining 2-day window. Same prompt content, 2 epochs, seed 0, rank 16,
   bs 1 × grad_accum 16 (effective batch 16), max_ctx 900, lr = frozen baseline
   LR from `LR_FREEZE.md`; no tuning on dev. Evaluate full dev once with the
   official scorer and label **fine-tuned**.

Every Phase J row reports official TAT-QA EM/F1, parameters (total/trainable),
tokens, latency, and peak memory. A 7B number is never tuned to match an earlier
claim; the old draft's numbers remain banned.

## 10. Change log

- 2026-12-15: frozen.
- 2026-12-15 (same day, before any corruption/seed run): added the partial-pass
  table and the single pre-registered escalation (§3a); added the equal tuning
  budget and LR-freeze rule (§4a); added the natural TAT-DQA OCR stress test and
  the page-level CER drop rule (§6); replaced gated Llama-3.2-1B with
  SmolLM2-1.7B (§8); added the scope-cut order (§9b). No result had been
  produced under the old text, so no gate moved after seeing data.
- 2026-12-15 (before any Phase J run): added Phase J local 4070 7B reference
  (§9c) with the after-test-split phase-order rule, 20-step QLoRA/inference
  probe, zero-shot 4-bit 7B dev rows, `<12 h/epoch` fine-tune gate, and
  Linux/WSL2 OS decision. Not a gate; no earlier result changes.
