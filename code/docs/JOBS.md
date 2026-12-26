# Job table — DocGraph-VLM paper plan

Naming: `jNN_<model>_<condition>_s<seed>`.
Model: `base` = Qwen2.5-0.5B text-only, `dg` = DocGraph-0.5B,
`base15`/`dg15` = 1.5B versions, `vlm` = patch-token reference.
Condition: `clean`, `flat`, `char10`, `char20`, `shuf`, `ocr`,
`tatdqa`, `tatdqa_ocr`, `nograph`, `novision`, `replace`, `gbias`, `cvca`.
Output: `/kaggle/working/out/<job_id>/` with `args.json`,
`eval_dev.json`, `eval_dev.official.json`, and the notebook log; zip it at the end.

Setup cells are identical for every job (`RUN_V2.md`). One job = one committed
notebook = one output folder. **Owners A1–A5 run their own accounts; logins are
never shared.** Jobs are assigned to people, not executed by one person on five
logins.

## Run order

1. **A0** (LR fairness sweep) — must finish before any seed run.
2. **A → B** (seeds + primary flat) — Gate 1 read after B.
3. **C → D/E/F/G/H** — in parallel where the gates allow.
4. **I** (test) — once, last among Kaggle jobs.
5. **J** (local 4070 7B reference) — strictly after I and all Kaggle work; not
   a gate and not counted in the Kaggle GPU-hour budget. If the 2-day hardware
   window does not fall after Phase I, skip and report as not run (§9c).

## Phase A0 — LR fairness sweep (7.5 h)

Both models get the same dev-only grid {1e-4, 2e-4, 4e-4} at `structured`,
seed 0, 2 epochs. **All three points are run under v2 seed handling**; the
earlier unseeded 2e-4 runs are pilots and are not used for the freeze. For
DocGraph, `--lr_egpre` is tied to `--lr`; graph-specific losses stay at their
defaults and are not tuned.

| job | command (after setup) | GPU h | owner | output |
|---|---|---|---|---|
| j00a_base_lr1e4_s0 | `04 --lr 1e-4 --seed 0` | 0.8 | A2 | `out/j00a_base_lr1e4_s0` |
| j00b_base_lr4e4_s0 | `04 --lr 4e-4 --seed 0` | 0.8 | A3 | `out/j00b_base_lr4e4_s0` |
| j00c_dg_lr1e4_s0 | `07 --lr 1e-4 --lr_egpre 1e-4 --seed 0` | 1.7 | A4 | `out/j00c_dg_lr1e4_s0` |
| j00d_dg_lr4e4_s0 | `07 --lr 4e-4 --lr_egpre 4e-4 --seed 0` | 1.7 | A5 | `out/j00d_dg_lr4e4_s0` |
| j00e_base_lr2e4_s0 | `04 --lr 2e-4 --seed 0` | 0.8 | A2 | `out/j00e_base_lr2e4_s0` |
| j00f_dg_lr2e4_s0 | `07 --lr 2e-4 --lr_egpre 2e-4 --seed 0` | 1.7 | A3 | `out/j00f_dg_lr2e4_s0` |

**Freeze rule:** per model, pick the LR with the highest official dev EM; ties go
to the lower LR. Write the choice into `LR_FREEZE.md` before launching Phase A.
The seed-0 winner is also the clean seed-0 result; only seeds 1–2 remain.

## Phase A — clean seeds (after A0 freeze) (5.3 h)

| job | command (after setup) | GPU h | owner | output |
|---|---|---|---|---|
| j01_dg_clean_s1 | `07 --seed 1 --epochs 2 --bs 2 --grad_accum 8 --no_grad_ckpt --eval_bs 16` | 1.7 | A2 | `out/j01_dg_clean_s1` |
| j02_base_clean_s1 | `04 --seed 1 --epochs 2 --bs 2 --grad_accum 8 --eval_bs 16` | 0.8 | A3 | `out/j02_base_clean_s1` |
| j03_ocr_calib | `11 --split dev --max_docs 12` (CPU) | 0.3 | A4 | `data/ocr_calib.json` |
| j04_base_clean_s2 | `04 --seed 2 ...` | 0.8 | A5 | `out/j04_base_clean_s2` |
| j05_dg_clean_s2 | `07 --seed 2 ...` | 1.7 | A2 | `out/j05_dg_clean_s2` |

## Phase B — primary, Gate 1 (7.5 h + 5.0 h conditional)

| job | command | GPU h | owner | output |
|---|---|---|---|---|
| j06_dg_flat_s0 | `07 --serialize flat --seed 0 ...` | 1.7 | A2 | `out/j06_dg_flat_s0` |
| j07_dg_flat_s1 | `07 --serialize flat --seed 1 ...` | 1.7 | A3 | `out/j07_dg_flat_s1` |
| j08_dg_flat_s2 | `07 --serialize flat --seed 2 ...` | 1.7 | A4 | `out/j08_dg_flat_s2` |
| j09_base_flat_s0 | `04 --serialize flat --seed 0 ...` | 0.8 | A5 | `out/j09_base_flat_s0` |
| j10_base_flat_s1 | `04 --serialize flat --seed 1 ...` | 0.8 | A2 | `out/j10_base_flat_s1` |
| j11_base_flat_s2 | `04 --serialize flat --seed 2 ...` | 0.8 | A3 | `out/j11_base_flat_s2` |

**Conditional, only if Gate 1 is 3/4 missing only the McNemar condition** (§3a):
j06b_dg_flat_s3, j07b_dg_flat_s4, j10b_base_flat_s3, j11b_base_flat_s4
(5.0 h total). Majority-vote McNemar over 5 seeds, α = 0.025. No other extra
seeds are permitted.

## Phase C — secondary conditions (20.1 h)

| job | command | GPU h | owner |
|---|---|---|---|
| j12–j13_dg_char10_s0..1 | `07 --noise_cer 0.10 --seed {0,1}` | 3.4 | A2/A3 |
| j14–j15_base_char10_s0..1 | `04 --noise_cer 0.10 --seed {0,1}` | 1.6 | A4/A5 |
| j16–j17_dg_char20_s0..1 | `07 --noise_cer 0.20 --seed {0,1}` | 3.4 | A2/A3 |
| j18–j19_base_char20_s0..1 | `04 --noise_cer 0.20 --seed {0,1}` | 1.6 | A4/A5 |
| j20–j21_dg_shuf_s0..1 | `07 --serialize shuffle --seed {0,1}` | 3.4 | A2/A3 |
| j22–j23_base_shuf_s0..1 | `04 --serialize shuffle --seed {0,1}` | 1.6 | A4/A5 |
| j24_dg_flat_nograph_s0 | `07 --serialize flat --no_graph` | 1.7 | A4 |
| j25_dg_flat_novision_s0 | `07 --serialize flat --no_vision` | 1.7 | A5 |
| j26_dg_flat_replace_s0 | `07 --serialize flat --cell_mode replace` | 1.7 | A2 |

`--noise_cer` is built into both trainers (no separate corruption script).
Before a noisy job, run the prompt gate with the same flag; it prints the
**measured** CER on real dev cells, e.g.
`08 --max_docs 20 --modes structured --noise_cer 0.10`.

## Phase D — method variants, Gate 2 (11.8 h)

| job | command | GPU h | owner |
|---|---|---|---|
| j27_gbias_smoke | `07 --serialize flat --graph_bias --max_train 2 --max_eval 2` | 0.2 | A3 |
| j28–j30_dg_gbias_s0..2 | `07 --serialize flat --graph_bias --seed {0,1,2}` | 5.4 | A2/A3/A4 |
| j31_cvca_smoke | `07 --serialize flat --cell_visual --max_train 2 --max_eval 2` | 0.2 | A5 |
| j32–j34_dg_cvca_s0..2 | `07 --serialize flat --cell_visual --seed {0,1,2}` | 6.0 | A2/A3/A4 |

First cut if time slips, in order: V2 (j31–j34), then V1 (j27–j30).

## Phase E — TAT-DQA, Gate 3 (18 h + CPU)

| job | command | GPU h | owner |
|---|---|---|---|
| j35_tatdqa_parse | `12 --split dev --max_pages 50` (CPU) | 0 | A5 |
| j35b_tatdqa_ocr | `12 --split dev --ocr --max_pages 50` (CPU; logs CER) | 0 | A4 |
| j36–j37_dg_tatdqa_s0..1 | `13 --model docgraph --seed {0,1}` | 6.0 | A2/A3 |
| j38–j39_base_tatdqa_s0..1 | `13 --model baseline --seed {0,1}` | 6.0 | A4/A5 |
| j39b–j39c_tatdqa_ocr_s0 | `13 --ocr --model {baseline,docgraph} --seed 0` | 6.0 | A2/A3 |

The OCR condition is reported even if the clean gate fails; it is 1 seed per
model and never overturns the clean gate.

## Phase F — scale, Gate 5 (26.2 h)

| job | command | GPU h | owner |
|---|---|---|---|
| j40_15b_probe | `07 --model Qwen/Qwen2.5-1.5B-Instruct --max_train 20 --epochs 1` | 0.3 | A2 |
| j41–j43_base15_s0..2 | `04 --model Qwen/Qwen2.5-1.5B-Instruct --grad_ckpt --seed {0,1,2}` | 6.9 | A3/A4/A5 |
| j44–j46_dg15_s0..2 | `07 --model Qwen/Qwen2.5-1.5B-Instruct --grad_ckpt --seed {0,1,2}` | 16.5 | A2/A3/A4 |
| j47_smollm2_1b7_s0 | `04 --model HuggingFaceTB/SmolLM2-1.7B-Instruct --seed 0` | 2.5 | A5 |

Gate 5 is read after j40: if DocGraph-1.5B is projected > 7 h/run, keep 1.5B
baseline-only and drop the 1.5B DocGraph seeds to 1.

## Phase G — efficiency, Gate 4 (6.5 h)

Code now exists (`14_train_patch_vlm.py`, `15_benchmark.py`; compiled and
local processor/suffix checks passed 2026-12-19; GPU smoke pending). Exact
notebook cells and attachment checks are in `HANDOFF_PHASE_E.md` §10.

| job | command | GPU h | owner |
|---|---|---|---|
| j48_smoke | `14 --max_train 2 --max_eval 2 --epochs 1 --bs 2 --grad_accum 1 --no_grad_ckpt --eval_bs 1` | ~0.1 | A2 |
| j48_vlm_finetune | `14 --model HuggingFaceTB/SmolVLM-500M-Instruct --seed 0 --epochs 2 --bs 2 --grad_accum 8 --lr 2e-4 --rank 16 --image_size 512 --eval_bs 8 --max_new_tokens 96 --save_every 200 --log_every 25` | 6.0 | A2 |
| j48_official | `09 --gold data/tatqa_dataset_dev.json --eval out/j48_vlm_finetune/eval_dev.json --out out/j48_vlm_finetune/eval_dev.official.json` | 0 | A2 |
| j49_smoke | `15 --systems structured,flat,docgraph,patch_vlm,qwen2vl --allow_fresh --max_samples 2 --warmup 1` | ~0.1 | A3 |
| j49_efficiency | `15 --split dev --seed 0 --max_samples 200 --warmup 20` with attached full outputs j00e/j00f/j09/j48, `--require_vlm_adapter`, and official JSONs | 0.5 | A3 |

- **j48** is the patch-token VLM fine-tune (scope-cuttable §9b #4). It uses the
  same 2 epochs, bs 2, grad_accum 8, LR 2e-4, LoRA r=16 and target protocol;
  LoRA is on the LM layers only, vision tower + connector frozen; labels are
  the target suffix only; no table text is given (table is an image at 512 px,
  no image splitting = 64 image tokens).
- **j49** benchmarks the five pre-registered §7 systems on the same
  deterministic 200 dev questions (seeded shuffle, seed 0), 20 warmup then
  prefill-only timing, p50/p95, peak GPU memory, context/image tokens, params,
  zero-shot vs fine-tuned labels. CPU tokenization/image preprocessing and H2D
  are outside the timer. It must run **alone on its GPU** (no parallel GPU
  job on that account) and its EM/F1 come only from verified
  `09_official_eval.py` `.official.json` files; missing official JSON → null.
- Gate 4 is readable only from **fine-tuned** DocGraph + patch-VLM rows with
  official JSONs; `15` marks other rows `NOT_READABLE`. If j48 is cut, keep
  j49 as the zero-shot patch-VLM cost row and report Gate 4 as not readable.
- Never pass `--allow_fresh` for j48/j49 paper runs (smokes only). Test split
  stays untouched.

## Phase H — low-data (2.7 h)

| job | command | GPU h | owner |
|---|---|---|---|
| j50–j52_dg_lowdata | `07 --train_frac {0.1,0.25,0.5} --seed 0` | 1.8 | A2/A3/A4 |
| j53–j55_base_lowdata | `04 --train_frac {0.1,0.25,0.5} --seed 0` | 0.9 | A5/A2/A3 |

`--train_frac` selects tables by a hash of the uid, so the subset is identical
across seeds and across both models.

## Phase I — test split, once (0.5 h)

| job | command | GPU h | owner |
|---|---|---|---|
| j56_test | `09 --gold data/tatqa_dataset_test_gold.json --eval .../test.json` (both models) | 0.5 | A2 |

## Phase J — local RTX 4070 7B reference (after Phase I only; not in Kaggle total)

OS: **Ubuntu 24.04 Linux** (native, or WSL2 Ubuntu 24.04 on a Windows host; not
native Windows). Commands are Linux bash and are listed in full in
`RUN_PHASEJ.md`. Run from the unzipped `docgraph-vlm-v2` root. The 7B row is a
measured reference; nothing is tuned to match older claims. Every row is labeled
zero-shot or fine-tuned; report parameters, tokens, latency, peak memory, and
official EM/F1. GPU hours are probe-dependent and are **not** part of the 106.1 h
Kaggle total.

| job | command (Linux, after setup; `BASE_LR` = baseline LR from `LR_FREEZE.md`) | when | output |
|---|---|---|---|
| j57_phasej_data | `01` download + `02 --split train/dev --max_docs 0` (CPU) | once, before j58 | `data/rendered/` |
| j58_probe | `17_phasej_7b.py probe --lr "$BASE_LR" --out phasej/probe.json` | first; always | `phasej/probe.json` |
| j59_zero_text | `17_phasej_7b.py zeroshot-text --out phasej/qwen25_7b_zeroshot_dev.json` | after j58; always | `phasej/qwen25_7b_zeroshot_dev.json` |
| j60_official_text | `09_official_eval.py --gold data/tatqa_dataset_dev.json --eval phasej/qwen25_7b_zeroshot_dev.json --out phasej/qwen25_7b_zeroshot_dev.official.json` | after j59 | `.official.json` |
| j61_vlm_smoke | `17_phasej_7b.py zeroshot-vlm --max_tables 2 --out phasej/qwen2vl_7b_smoke.json` | after j58; fit test | `phasej/qwen2vl_7b_smoke.json` |
| j62_zero_vlm | `17_phasej_7b.py zeroshot-vlm --out phasej/qwen2vl_7b_zeroshot_dev.json` | only if j61 exits 0 | `phasej/qwen2vl_7b_zeroshot_dev.json` |
| j63_official_vlm | `09_official_eval.py ... phasej/qwen2vl_7b_zeroshot_dev.json ...` | after j62 | `.official.json` |
| j64_qlora | `17_phasej_7b.py qlora --lr "$BASE_LR" --out phasej/qwen25_7b_qlora_s0` | **only** if j58 projected epoch < 12.0 h and `2×epoch + 3 h ≤ remaining 2-day window` | `phasej/qwen25_7b_qlora_s0/eval_dev.json` |
| j65_official_qlora | `09_official_eval.py --gold data/tatqa_dataset_dev.json --eval phasej/qwen25_7b_qlora_s0/eval_dev.json --out phasej/qwen25_7b_qlora_s0/eval_dev.official.json` | after j64 | `.official.json` |

Gate rule for j64: if the probe fails `<12 h/epoch` or the 2-day window cannot
fit `2 × projected_epoch_hours + 3 h`, skip j64/j65 and report zero-shot +
probe as the Phase J result. If j61/j62 OOM, report “did not fit 16 GB at
default processor resolution” with the log; do not downscale or retry.

## Totals

| phase | GPU h |
|---|---|
| A0 (LR fairness) | 7.5 |
| A + B (seeds + primary) | 12.8 |
| C (secondary + ablations) | 20.1 |
| D (method) | 11.8 |
| E (TAT-DQA + OCR) | 18.0 |
| F (scale) | 26.2 |
| G (efficiency) | 6.5 |
| H + I | 3.2 |
| **total** | **106.1** |
| +20% rerun buffer | **~127** |
| available (5 × 30 h) | 150 |

Contingency: if the A0 freeze changes an LR, add the affected model's seeds 1–2
plus its condition reruns (≤ 15 h). That can exceed 150 h only in combination
with the conditional escalation; if so, apply the scope-cut order in §9b of
`PRE_REGISTRATION.md` (V2 → V1 → low-data → patch VLM fine-tune). Seeds and
TAT-DQA are never cut.

Calendar at 4–5 parallel jobs/day: ~2 weeks of compute. Phase G code now
exists; the binding constraint is loading/smoke-testing it and attaching the
trained outputs for j49, not GPU hours.

## Dependencies

- Phase A0 needs `docgraph-vlm-v2.zip` uploaded (seed + serialize + noise + official eval).
- Phase A needs `LR_FREEZE.md` written from A0.
- Phase B needs `08_check_cache.py --modes structured flat shuffle` to pass.
- Phase C needs the same gate with `--noise_cer 0.10` / `0.20`.
- Phase D needs Gate 1 read; `--graph_bias` / `--cell_visual` need their smoke tests.
- Phase E needs `12_parse_tatdqa.py` + `13_train_page.py` and the 50-page gate.
- Phase G needs `14_train_patch_vlm.py` + `15_benchmark.py` (rebuilt package),
  j48 smoke → j48 → official scorer, then j49 alone with attached full outputs
  of j00e/j00f/j09/j48 and verified official JSONs; do not cut the official scorer.
- Phase F needs Gate 1 read; j40 is the timing gate.
- Phase H needs the final configuration frozen.
- Phase I is last among Kaggle jobs, once.
- Phase J needs Phase I and all Kaggle work done, the local RTX 4070 Linux/WSL2
  setup, rendered train/dev data locally, `LR_FREEZE.md` filled, and
  `scripts/17_phasej_7b.py`; see `RUN_PHASEJ.md`. If the 2-day window is not
  after Phase I, Phase J is skipped and reported as not run.
