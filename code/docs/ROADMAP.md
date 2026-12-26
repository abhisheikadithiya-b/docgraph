# Roadmap / status tracker — DocGraph-VLM

Last updated: **2026-12-22**
Canonical plan: `PRE_REGISTRATION.md`, `JOBS.md`. Parallel ops:
`PARALLEL_PLAN.md`. Results: `results/phaseA/SUMMARY.md`,
`results/phaseB/SUMMARY.md`, `LR_FREEZE.md`.

## Where we are

**Phase A is complete** (A0 LR sweep frozen at 2e-4, clean structured seeds
3/3 for both models, j03 OCR calibration done). **Phase B Gate 1 is complete
and FAILED (2026-12-18): 2 of 4 pre-registered conditions met** — mean ΔEM
+0.92 pp (< +3.00 required), all 3 seeds positive, 0/3 McNemar significant
under Holm (need ≥ 2/3), DocGraph mean EM 70.14 (≥ 60). No escalation: §3a
allows it only for 3/4 missing only McNemar. Per §3a the primary claim becomes
the **efficiency + diagnostic result**; there are no further architecture
iterations on TAT-QA, so **Phase D is dropped**. The test split was evaluated
once on 2026-12-22 (j56: baseline 67.83 / DocGraph 68.67 EM, Δ +0.84 pp,
p = 0.3326, n = 1663; `results/phaseI/SUMMARY.md`). Do not rerun it.

**Phase C is 15/15 verified (j12–j26, 2026-12-18)** — char noise 10%/20% and
shuffle, 2 seeds per model, plus flat ablations j24–j26 (1 seed), all matched
to the official scorer. Headline: ΔEM +0.84 pp (char10), +0.72 pp (char20),
**+11.09 pp (shuffle, both seeds significant)**; character noise does not
increase the DocGraph advantage. Flat ablations vs seed-0 j06: no_graph
+0.06 pp, no_vision +0.18 pp (both n.s.), cell_mode=replace −49.52 pp
(collapse). Details: `results/phaseC/SUMMARY.md`. Phase C is diagnostic
evidence, not a gate. **Phase E is COMPLETE; Gate 3 FAILED (read
2026-12-19).** All four clean jobs verified: baseline j38/j39 2-seed mean
**58.64 ± 0.08 EM / 65.56 ± 0.04 F1**, DocGraph j36/j37 **60.13 ± 0.13 EM /
66.67 ± 0.42 F1**, mean ΔEM **+1.49 ± 0.21 pp** (< +3.00 required), both seeds
positive (+1.34 / +1.64), exact McNemar p 0.1471 / 0.0773 (both > 0.05).
No extra seeds or tuning. Clean 50-page gate j35 **PASS** (100 / 98.65 /
100%); first OCR 50-page gate j35b **FAIL**
(answer-in-evidence 86.54% vs ≥90%) was traced to the old greedy parser OCR
alignment bug. **Fixed in rebuilt `docgraph-vlm-v2.zip`**: block-scoped,
visual-line-band, geometry/order-only monotonic alignment (clean word text
never used to select OCR tokens; thresholds unchanged). **j35b rerun PASS on
Kaggle**: 43 docs / 47 pages / 258 q kept; block mapping 100%, evidence
96.26%, table lines split 100%; OCR mean CER 0.0469, token recall 0.9737;
2 docs dropped (small-zip/per-page-log snapshot pending). Smoke j35c
completed (engineering only: both models train/eval and write outputs,
~0.6–0.8 s/training step). **Clean TAT-DQA DocGraph j36/j37 are verified**
(official dev n = 1644; EM 60.04 / 60.22, F1 66.37 / 66.97; 2-seed mean
60.13 EM / 66.67 F1, range 0.18 / 0.60; official rescores match; measured
~2.6–2.7 h/job training+eval). **Clean baseline j38/j39 are verified**
(EM 58.70 / 58.58, F1 65.59 / 65.53; 2-seed mean 58.64 ± 0.08 EM / 65.56 ± 0.04
F1); **Gate 3 FAILED** (mean ΔEM +1.49 ± 0.21 pp, both seeds positive +1.34 /
+1.64, McNemar p = 0.1471 / 0.0773). **N5 OCR j39b/j39c are verified**
(secondary stress, n=1644 with 18 dropped-doc questions scored empty):
baseline EM 53.71/F1 60.87, DocGraph EM 54.44/F1 61.28, ΔEM +0.73 (McNemar
p=0.4457, bootstrap CI [−0.97, +2.43]; matched n=1626: 54.31 vs 55.04, Δ+0.74);
full-split OCR gate PASSES. Phase G: GPU smoke completed (engineering only);
**j48 full verified** — official TAT-QA dev EM **48.38** / F1 **56.22**
(n=1668; 10071.9 s commit runtime; `results/phaseG/SUMMARY.md`). **j49
pending**: the full `j48_vlm_finetune` output (including the 34 MB adapter) is
saved in Notebook B's Output tab, but the 118 KB small zip has no weights; it
must be downloaded/saved as a private dataset and attached with the full
j00e/j09/j00f outputs before j49 can run. Efficiency remains central to the
paper.

## Phase tracker

| Phase | Scope | Jobs | Planned GPU h | Status |
|---|---|---|---|---|
| A0 | LR fairness sweep | j00a–j00f | 7.5 | **DONE** 2026-12-16 — both models frozen at 2e-4 |
| A | clean structured seeds + OCR calibration | j00e/j00f (seed 0), j01/j02, j04/j05, j03 | 5.3 | **DONE** 2026-12-17 — 3 seeds/model, j03 done |
| B | **Gate 1** — flat, 3 seeds each | j06–j11 | 7.5 | **DONE 2026-12-18 — FAIL** (2/4; no escalation) |
| C | secondary conditions + ablations | j12–j26 | 20.1 | **DONE 2026-12-18 — 15/15 verified**; no gate |
| D | method variants, Gate 2 | j27–j34 | 0 (was 11.8) | **DROPPED** — §3a: no further architecture iterations after Gate 1 fail |
| E | TAT-DQA, **Gate 3** | j35–j39c | 18.0 + CPU | **DONE 2026-12-19 — Gate 3 FAIL** (baseline 58.64 ± 0.08 EM / 65.56 ± 0.04 F1; DocGraph 60.13 ± 0.13 EM / 66.67 ± 0.42 F1; ΔEM +1.49 ± 0.21 pp, p = 0.1471/0.0773; OCR Δ+0.73 n.s.) |
| F | scale, Gate 5 | j40–j47 | 26.2 | pending — flags exist; j40 probe first; optional diagnostic |
| G | efficiency, **Gate 4** | j48–j49 | 6.5 | **in progress** — smoke done; **j48 verified** (official EM 48.38 / F1 56.22, n=1668, 10071.9 s); **j49 pending** — attach full `j48_vlm_finetune` output (saved in Notebook B Output; 34 MB adapter) + full j00e/j09/j00f outputs + code |
| H | low-data | j50–j55 | 2.7 | pending — `--train_frac` exists; after configuration freeze |
| I | test split — **once** | j56 | 0.5 | **DONE 2026-12-22** — baseline 67.83 / DocGraph 68.67 EM, Δ +0.84 pp, p = 0.3326, n = 1663; once, no rerun (`results/phaseI/SUMMARY.md`) |
| J | local RTX 4070 7B reference | j57–j65 | not Kaggle | parked — strictly after Phase I + all Kaggle work; needs 2-day window |
| Paper | efficiency + diagnostic write-up | — | — | outline exists (`PAPER_OUTLINE.md`); no claims beyond measured runs |

### Remaining Kaggle GPU-hour estimate (Gate 1 read, D dropped)

| Phase | GPU h | Notes |
|---|---|---|
| C secondary + ablations | 20.1 | **DONE 2026-12-18**; 15/15 verified |
| E TAT-DQA + OCR | 18.0 | **DONE** — Gate 3 FAILED; j36–j39c verified (5.3 h train+eval for j36/j37; OCR full-split gate PASS); no extra seeds/tuning |
| F scale | 26.2 | optional diagnostic; j40 probe first; may drop DocGraph-1.5B seeds 3→1 if >7 h/run |
| G efficiency | 6.5 | smoke done; j48 verified (48.38 EM / 56.22 F1, n=1668, 10071.9 s); j49 complete (official EM 70.50 / 69.36 / 72.54 / 48.38; Gate 4 PASS) |
| H low-data | 2.7 | code ready |
| I test split (once) | 0.5 | locked until everything above is frozen |
| **total** | **74.0** | **≈ 88.8 h with 20% rerun buffer** (D's 11.8 h removed) |

**After Phases C and E** (C 20.1 h + E 18.0 h done): remaining = F 26.2
+ G 6.5 + H 2.7 + I 0.5 = **35.9 h** (≈ 43.1 h with 20% buffer). With 3
accounts that is ≈ 12.0 h/account (≈ 14.4 with buffer) — fits one quota week.
C is diagnostic evidence, not a gate; E is complete and Gate 3 FAILED. The
remaining gates are Gate 4 (G) and optional Gate 5 (F).

Phase J (local RTX 4070 7B reference) is not Kaggle time and runs only after
Phase I. No conditional escalation is permitted (Gate 1 = 2/4, not 3/4).

### Parallel scenario — 3 accounts (`PARALLEL_PLAN.md`)

With 3 accounts (3 × 30 = 90 GPU h/week): 74.0 h is **24.7 h per account**
(≈ 29.6 h/account with the 20% buffer) — fits one quota week with headroom.
Kaggle T4 x2 bills **1 quota h per wall-clock hour** and each account may run
**2 GPU commit sessions at once** (2 parallel sessions burn 2 quota h/h —
calendar compression only, no extra quota). Up to 6 concurrent jobs across 3
accounts, but each account's 30 h/week remains the cap. Estimated wall-clock:
**~1–1.5 weeks** (dominated by writing the E/G code), vs ~2.5 quota weeks on
one account. Each account must be a different real person logging in
themselves; no shared logins; j56 test once, last, on one account. Parallel
runs do not change training/eval results (fixed seeds); parallel wall times
are not efficiency evidence (j49 benchmark runs alone).

## Phase E snapshot — COMPLETE; Gate 3 FAILED (read 2026-12-19)

Detailed record: `results/phaseE/SUMMARY.md`. Clean TAT-DQA dev n = 1644
(official scorer), frozen LR 2e-4 both models.

| job | model | seed | official EM | official F1 | verified |
|---|---|---|---|---|---|
| j36_dg_tatdqa_s0 | DocGraph | 0 | 60.04 | 66.37 | ✓ |
| j37_dg_tatdqa_s1 | DocGraph | 1 | 60.22 | 66.97 | ✓ |
| j38_base_tatdqa_s0 | baseline | 0 | 58.70 | 65.59 | ✓ |
| j39_base_tatdqa_s1 | baseline | 1 | 58.58 | 65.53 | ✓ |
| 2-seed mean ± std | DocGraph | 0,1 | **60.13 ± 0.13** | **66.67 ± 0.42** | — |
| 2-seed mean ± std | baseline | 0,1 | **58.64 ± 0.08** | **65.56 ± 0.04** | — |

Paired per seed (DocGraph − baseline): seed 0 ΔEM +1.34 pp, McNemar
p = 0.1471, bootstrap 95% CI [−0.36, +3.10]; seed 1 ΔEM +1.64 pp, p = 0.0773,
CI [−0.12, +3.47]. Mean ΔEM **+1.49 ± 0.21 pp** (needs ≥ +3.00 → fail);
both seeds positive (pass); p < 0.05 (fail, both > 0.05). **Gate 3 FAILED.**
No extra seeds/tuning on TAT-DQA.

All four args are identical except model/seed/out; n = 1644 each, same uid
order as official dev gold, official rescores match exactly. Zip-timestamp
measured runtime (training + eval, excludes parse/download): j36 2 h 43 m,
j37 2 h 37 m, j38 1 h 51 m 52 s, j39 1 h 43 m 26 s. j35b
OCR rerun PASS on Kaggle: block mapping 100%, answer-in-evidence 96.26%,
table lines split 100%; 43 docs / 47 pages / 258 questions kept; mean OCR
CER 0.0469, token recall 0.9737; 2 docs dropped. N5 OCR j39b/j39c are verified
(secondary stress, n=1644 with 18 dropped-doc questions scored empty):
baseline EM 53.71/F1 60.87, DocGraph EM 54.44/F1 61.28, ΔEM +0.73 (McNemar
p=0.4457, bootstrap 95% CI [−0.97, +2.43]; matched n=1626: 54.31 vs 55.04,
Δ+0.74); full-split OCR gate PASSES. The test split remains untouched.

## Phase B — Gate 1 snapshot (flat serialization, frozen LR 2e-4, FINAL)

All six jobs verified; recorded official JSONs match local official rescore;
n = 1668, identical uid order, no warnings. Details:
`results/phaseB/SUMMARY.md`.

| seed | baseline EM / F1 | DocGraph EM / F1 | ΔEM | McNemar p | 95% CI |
|---|---|---|---|---|---|
| 0 | 69.36 / 76.54 (j09) | 70.56 / 77.66 (j06) | +1.20 pp | 0.1495 (97 vs 77) | [−0.30, +2.76] |
| 1 | 69.06 / 76.34 (j10) | 69.84 / 77.16 (j07) | +0.78 pp | 0.3588 (92 vs 79) | [−0.78, +2.34] |
| 2 | 69.24 / 76.70 (j11) | 70.02 / 77.43 (j08) | +0.78 pp | 0.3531 (90 vs 77) | [−0.72, +2.28] |
| **mean ± std** | **69.22 ± 0.15 / 76.53 ± 0.18** | **70.14 ± 0.37 / 77.42 ± 0.25** | **+0.92 ± 0.24 pp** | 0/3 under Holm | — |

Gate 1 checks: #1 mean ΔEM ≥ +3.00 → +0.92 **FAIL**; #2 all 3 seeds positive
→ PASS; #3 ≥2/3 McNemar under Holm (0.0167/0.025/0.05) → 0/3 **FAIL**;
#4 DocGraph mean EM ≥ 60 → 70.14 PASS. **2/4 → FAIL**, no escalation.
Per-type 3-seed ΔEM: span +0.81, multi-span +2.30, arithmetic +0.93,
count −6.25.

## Phase C snapshot (secondary conditions + ablations, 15/15 verified)

All verified against the official scorer; n = 1668, identical uid order.
Details: `results/phaseC/SUMMARY.md`.

| condition | baseline EM / F1 | DocGraph EM / F1 | ΔEM (2 seeds) | McNemar |
|---|---|---|---|---|
| char10 | 43.11 / 53.12 | 43.95 / 53.95 | +0.84 (range 0.72) | 0.6355 / 0.1746 |
| char20 | 31.27 / 40.44 | 31.98 / 41.59 | +0.72 (range 0.00) | 0.3904 / 0.3933 |
| shuffle | 46.37 / 54.15 | 57.46 / 64.78 | **+11.09** (range 0.36) | 2.5e-21 / 4.5e-21 |

Holm across the six secondary tests: 2/6 rejections, both shuffle seeds.
Character noise does not increase the advantage; shuffle is the one clear
separation and is consistent with the graph preserving row/column structure
under permutation.

Flat ablations (seed 0 vs j06 = 70.56 / 77.66; official scorer, n = 1668):
no_graph j24 = 70.62 / 77.73 (+0.06 pp, McNemar p = 1.00);
no_vision j25 = 70.74 / 77.81 (+0.18 pp, p = 0.87);
cell_mode=replace j26 = 21.04 / 28.12 (−49.52 pp, p ≈ 1.3 × 10⁻²⁰¹).
Removing graph or vision does not change flat seed-0 EM; replacing cell text
collapses it. These are flat-only ablations; no shuffle ablation was run, so
they do not isolate the source of the shuffle gap.

## Phase A result snapshot (clean structured control)

Official TAT-QA dev, n = 1668, frozen LR 2e-4:

| seed | baseline EM / F1 | DocGraph EM / F1 | ΔEM |
|---|---|---|---|
| 0 | 70.50 / 77.82 (j00e) | 72.54 / 79.32 (j00f) | +2.04 pp |
| 1 | 69.36 / 76.32 (j02) | 72.24 / 79.13 (j01) | +2.88 pp |
| 2 | 71.28 / 77.98 (j04) | 72.12 / 79.01 (j05) | +0.84 pp |
| mean ± std | 70.38 ± 0.97 / 77.37 ± 0.92 | 72.30 ± 0.22 / 79.15 ± 0.16 | +1.92 ± 1.03 pp |

Paired stats: seed 0 p=0.0188, seed 1 p=0.0008, seed 2 p=0.3326 (McNemar
exact); 2/3 pass Holm. **Not Gate 1** — descriptive control only.

j03 OCR calibration (12 dev tables, token recall): clean 0.9374, mild 0.8366,
moderate 0.2630, severe 0.0000. CER is order-sensitive and not usable as OCR
accuracy (see `results/phaseA/SUMMARY.md`).

## Remaining work — ordered (updated 2026-12-19)

Estimates are labelled: **measured/plan** for Phase E/job GPU hours, and
**estimate** for wall-clock / engineering effort. Phases C and E are done
(Gate 3 FAILED). Full commands: `HANDOFF_PHASE_E.md`; job flags: `JOBS.md`.
The verified j38/j39 files are in `results/phaseE/j38_base_tatdqa_s0/` and
`results/phaseE/j39_base_tatdqa_s1/`.

| # | Step / job | Phase | Status | Est. GPU quota | Est. wall / CPU | Dependency / readout |
|---|---|---|---|---|---|---|
| 1 | Receive & snapshot j35b small zip + per-page log | E | gate PASS; zip optional | 0 | ~5–10 min CPU | full-split OCR gate artifacts verified from j39b/j39c |
| 2 | Finish/collect j38 & j39 clean baseline (N4) | E | **done** | 0 remaining | measured 1 h 52 m / 1 h 43 m train+eval | verified |
| 3 | Read Gate 3 (rescore, per-seed ΔEM, McNemar, bootstrap) | E | **done 2026-12-19 — FAIL** | 0 | completed | `results/phaseE/SUMMARY.md` |
| 4 | j39b baseline OCR seed 0 | E/N5 | **verified** | 6.0 planned for N5 pair | 1 h 47 m train+eval measured (parse not timed) | full-dev EM 53.71/60.87; outputs + `_ocr_diag.zip` verified |
| 5 | j39c DocGraph OCR seed 0 | E/N5 | **verified** | (in N5 pair above) | 2 h 37 m train+eval measured (parse not timed) | full-dev EM 54.44/61.28; Δ+0.73, p=0.4457 n.s.; full-split OCR gate PASS |
| 6 | Verify N5 outputs + write OCR secondary | E | **done 2026-12-19** | 0 | completed | `results/phaseE/SUMMARY.md`; report even if Gate 3 fails |
| 7 | Phase G code + smoke (`14_train_patch_vlm.py`, `15_benchmark.py`) | G | **done 2026-12-19** (engineering only; smoke zip returned) | 0 (engineering) | completed | must precede j48/j49; exact commands in `HANDOFF_PHASE_E.md` §10 |
| 8 | j48_vlm_finetune (SmolVLM-500M patch VLM) | G | **verified** — official EM 48.38 / F1 56.22 (n=1668); runtime 10071.9 s | 6.0 plan | measured run, training+eval | Gate 4; full output saved in Notebook B Output (adapter 34 MB) — attach to j49 (small zip alone lacks weights); scope-cuttable (§9b #4), keep j49 |
| 9 | j49_efficiency benchmark (200 samples, all systems) | G | pending — attach full j48 + full j00e/j09/j00f outputs | 0.5 plan | ~0.5–1 h wall; run alone | Gate 4 cost table |
| 10 | Read Gate 4 + efficiency/diagnostic summary | G | blocked on #9 | 0 | ~1 h CPU | primary post-Gate-1 claim |
| 11 | j40_15b_probe | F | optional | 0.3 plan | ~0.3–0.5 h | first; timing probe; if projected >7 h/run reduce DocGraph-1.5B seeds 3→1 |
| 12 | j41–j43 baseline 1.5B seeds 0–2 | F | optional | 6.9 plan (~2.3/job) | ~2.5–3 h/job estimate | shared protocol |
| 13 | j44–j46 DocGraph 1.5B seeds 0–2 | F | optional | 16.5 plan (~5.5/job); ~5.5 if seeds→1 | ~5.5–6 h/run estimate | subject to j40 probe / scope-cut #5 |
| 14 | j47 SmolLM2-1.7B baseline seed 0 | F | optional | 2.5 plan | ~2.5–3 h estimate | 1 seed |
| 15 | j50–j55 low-data (`--train_frac` 0.1/0.25/0.5) | H | pending; code ready | 2.7 plan (1.8 DG + 0.9 base) | ~0.6 h/job DG, ~0.3 h/job base; ~0.6–1 h if parallel | after final config frozen; scope-cut #3 |
| 16 | j56 once-only test split | I | **DONE 2026-12-22** | 0.5 plan | completed | baseline 67.83 / DocGraph 68.67 EM, Δ +0.84 pp, p = 0.3326, n = 1663; no rerun (`results/phaseI/SUMMARY.md`) |
| 17 | Phase J local RTX 4070 7B reference (j57–j65) | J | parked | local GPU, not Kaggle 74 h | bounded by 2-day local window; j57 CPU, j58 probe, j59–j60 zero-shot text, j61–j63 VLM if fits, j64–j65 QLoRA only if probe <12 h/epoch and 2×epoch+3 h fits | strictly after Phase I; skip/report if no 2-day window |
| 18 | Paper write-up (measured-only) | Paper | after runs | 0 | estimate ~1–3 days after data complete (not measured) | every number from logged JSONs |
| 19 | j00d eval JSON housekeeping (optional) | A0 | open | 0 | ~5–10 min CPU | summary already recorded 71.52 / 78.11 |

Remaining GPU totals (plan, after E done): G 6.5 h (or 0.5 h if j48 is
scope-cut); F 26.2 h optional (≈15.2 h if DocGraph-1.5B seeds drop 3→1);
H 2.7 h optional; I 0.5 h; Phase J local and not in the Kaggle budget. With 3
accounts and the 20% buffer, remaining non-optional work fits inside the weekly
quota once Phase G is smoke-tested.

## Next actions

1. **Gate 1 is read: FAIL** — report it as the negative primary result; do not
   rerun flat seeds or add seeds (no escalation applies).
2. **Phase C is complete (15/15)** — j12–j26 verified and appended to
   `results/phaseC/SUMMARY.md`; no gate depends on them.
3. **Phase E is complete; Gate 3 FAILED** (`results/phaseE/SUMMARY.md`):
   clean baseline j38/j39 and DocGraph j36/j37 verified, n = 1644, official
   rescodes match; ΔEM +1.49 ± 0.21 pp, both seeds positive, McNemar p =
   0.1471 / 0.0773. No extra TAT-DQA seeds/tuning. j35 clean gate PASS; j35b
   OCR rerun PASS; N5 OCR j39b/j39c verified (secondary Δ+0.73 n.s.;
   full-split OCR gate PASS). **Phase G in progress:** GPU smoke done;
   **j48 verified** (official EM 48.38 / F1 56.22, n=1668,
   `results/phaseG/SUMMARY.md`). **Next: attach full `j48_vlm_finetune` output
   (saved in Notebook B Output; adapter + eval JSON) and full
   j00e/j09/j00f/j48 outputs → run j49 alone → read Gate 4.** Gate 4 is readable only
   from fine-tuned DocGraph + patch-VLM rows with verified official JSONs.
4. **Phase F** only as compute/diagnostic allows: j40 probe first, then its
   jobs; Gate 5 fallback drops DocGraph-1.5B seeds to 1 if projected > 7 h/run.
5. Phase H after the final configuration is frozen.
6. **Phase I is DONE (j56, 2026-12-22):** baseline 67.83 / DocGraph 68.67 EM,
   Δ +0.84 pp, p = 0.3326, n = 1663; once-only, do not rerun. Next: Phase J
   locally if the 2-day RTX 4070 window exists; otherwise skip/report not run
   and move to the paper write-up.

## Open items

- `j00d` eval JSON not collected yet (its official summary 71.52 / 78.11 is
  recorded; optional via `export_small` with the j00d notebook attached).
- Full model checkpoints remain in the Kaggle notebook outputs; only the small
  JSON zips are downloaded.
- Phase D code (`--graph_bias`, `--cell_visual`) will not be written/run
  (dropped after Gate 1 fail per §3a).
- Phase J requires a 2-day RTX 4070 Linux/WSL2 window after Phase I; if it
  does not align, skip and report as not run (`PRE_REGISTRATION.md` §9c).

---

## Post-hoc additions (2026-12-20)

Appended 2026-12-21; every line above this heading is unchanged (frozen).
Scope: **post-hoc / exploratory**. Nothing here changes the pre-registered
phases A0–I, the Gate 1 FAIL, the Gate 3 FAIL, or the Gate 4 PASS. One job =
one committed notebook = one output folder; dev-only unless stated; no
`--allow_fresh` for paper runs; every number below comes from
`09_official_eval.py` official JSONs (baseline in `--eval`, new run in
`--eval2`).

### Post-hoc 1 — Structured 3-seed result: DONE (no new runs)

- **Goal.** Record the clean structured 3-seed control with pooled paired
  statistics.
- **Why it matters for the paper.** It is the only clean condition with 3
  seeds per model; it is descriptive evidence only and never overturns Gate 1
  FAIL.
- **Source script / source `args.json`:** `pooled_struct.py` reads the six
  saved eval JSONs (`results/a0/eval/j00e_base_lr2e4_s0/eval_dev.json`,
  `results/a0/eval/j00f_dg_lr2e4_s0/eval_dev.json`,
  `results/phaseA/j02_base_clean_s1.eval_dev.json`,
  `results/phaseA/j01_dg_clean_s1.eval_dev.json`,
  `results/phaseA/j04_base_clean_s2.eval_dev.json`,
  `results/phaseA/j05_dg_clean_s2.eval_dev.json`) using the official scorer
  from `09_official_eval.py`. Source `args.json` copies are the original
  job `args.json` files (j00e/j00f/j02/j01/j04/j05).
- **Exact fields to change.** None. No new run, no flag or config change.
- **Script / flag status.** **DONE / EXISTS** — `pooled_struct.py` exists;
  all six official JSONs exist; no missing script.
- **Decision rule (written before the read).** Descriptive only, no gate:
  record mean ± std over seeds, pooled paired ΔEM, bootstrap 95% CI (10k
  resamples, seed 0), and per-seed exact McNemar p. Do not re-run seeds or
  change LR; the frozen LR is 2e-4.
- **Measured result.** Seeds 0/1/2 official EM: baseline j00e/j02/j04
  **70.50 / 69.36 / 71.28**, DocGraph j00f/j01/j05 **72.54 / 72.24 / 72.12**;
  ΔEM **+2.04 / +2.88 / +0.84 pp**; baseline mean 70.38 ± 0.97 EM / 77.37 ±
  0.92 F1; DocGraph mean 72.30 ± 0.22 EM / 79.15 ± 0.16 F1; mean ΔEM
  **+1.92 ± 1.03 pp**. Pooled (`pooled_struct.py`): **+1.92 pp, 95% CI
  [+0.80, +3.04]**. Per-seed McNemar exact p = 0.0188 / 0.0008 / 0.3326
  (2/3 pass Holm). This is the clean control, not Gate 1.
- **Expected outputs.** The two printed lines from `pooled_struct.py`
  (`POOLED structured mean dEM: +1.92 pp`; `95% CI [+0.80, +3.04]`) and this
  record.
- **Scoring.** Official scorer only. Per-seed pairs use baseline in `--eval`,
  DocGraph in `--eval2`, e.g.
  `python scripts/09_official_eval.py --gold .official/tatqa_dataset_dev.json --eval results/a0/eval/j00e_base_lr2e4_s0/eval_dev.json --eval2 results/a0/eval/j00f_dg_lr2e4_s0/eval_dev.json --out /tmp/pair_s0.json`
  (same for j02→j01 and j04→j05); pooled read:
  `.venv/bin/python pooled_struct.py`.
- **GPU hours.** 0 new (no run). Original jobs' logged GPU hours:
  **UNKNOWN: read from Kaggle version page** (see ledger, item 7). Planned hours already
  in phase A0/A rows (2.5 h + 5.0 h for these six jobs).

### Post-hoc 2 — Box-zeroing control (shuffle, seed 0): j79 — COLLAPSE (branch closed)

- **Goal.** Zero all cell boxes immediately before EGPRE on the shuffle
  condition (seed 0) with graph and vision disabled, to test whether the
  box/geometry pathway carries the shuffle gain.
- **Why it matters for the paper.** Shuffle is the one clear separation
  (+11.09 pp, both seeds significant); flat ablations did not isolate a
  component. This is the direct box/geometry ablation.
- **Source script / source `args.json`.** `07_train_docgraph.py`; EGPRE/RGAT
  code is `docgraph_model.py`. Copy `out/j20_dg_shuf_s0/args.json`.
- **Exact fields to change** (all others identical): `no_graph: false → true`;
  `no_vision: false → true`; `zero_boxes: false → true`; `out:
  "/kaggle/working/out/j20_dg_shuf_s0" → "/kaggle/working/out/j79_dg_shuf_zerobox_s0_posthoc"`.
  Frozen LR 2e-4, lr_egpre 2e-4, epochs 2, bs 2, grad_accum 8, seed 0,
  `serialize: shuffle`, eval_bs 16, max_ctx 900, no_grad_ckpt true.
- **Where boxes and `edge_attr` enter.** `07_train_docgraph.py`: `boxes` are
  cached from `cell["box"]` (line 152) and `edge_attr` from `graph["edge_attr"]`
  (line 155); batched boxes are concatenated at line 458 and passed to
  `egpre(...)` at line 461 together with `edge_index, edge_type, edge_attr`
  (edge tensors come from lines 438–454; `--no_graph` sets them empty/zero).
  In `docgraph_model.py` (`EGPRE.forward`, line 177): boxes feed three places —
  `self.roi(feat, boxes)` (line 185), `self.rgat(text_emb, boxes, ...)` (line
  186), and `fourier_2d(boxes, ...)` (line 187); inside `RGAT.forward` (line
  145) boxes are concatenated to text embeddings (line 147), and `edge_attr`
  enters `RGATLayer.forward` as `e_att` (line 129) and `e_msg` (line 130).
  `--zero_boxes` zeroes only `boxes_t` (so all three box consumers get zero);
  with `--no_graph --no_vision` on j79, edges/`edge_attr` and the vision map
  are absent as well, leaving cell text embeddings + prompt only.
- **Minimal diff (already applied 2026-12-20; not pending).**
  ```diff
  --- a/scripts/07_train_docgraph.py
  +++ b/scripts/07_train_docgraph.py
  @@ -225,6 +225,7 @@
       ap.add_argument("--no_calc", action="store_true", help="arithmetic: answer directly (no formula)")
       ap.add_argument("--no_graph", action="store_true", help="ablation: no graph edges")
       ap.add_argument("--no_vision", action="store_true", help="ablation: no SigLIP (zero feature map)")
  +    ap.add_argument("--zero_boxes", action="store_true", help="post-hoc: zero cell boxes before EGPRE")
       ap.add_argument("--cell_mode", choices=["add", "replace"], default="add")
       ap.add_argument("--max_ctx", type=int, default=900, help="token budget for table + paragraphs")
       ap.add_argument("--serialize", choices=["structured", "flat", "shuffle"],
  @@ -454,7 +455,10 @@
           batch_nodes = torch.cat(batch_nodes)
   
           with torch.autocast("cuda", dtype=torch.float16):
  -            out = egpre(feat, torch.cat(boxes), text_emb, batch_nodes,
  +            boxes_t = torch.cat(boxes)
  +            if a.zero_boxes:
  +                boxes_t = torch.zeros_like(boxes_t)
  +            out = egpre(feat, boxes_t, text_emb, batch_nodes,
                           edge_index, edge_type, edge_attr)
           zs = list(out["z"].split(torch.bincount(batch_nodes, minlength=Bt).tolist()))
           states = {}
  ```
  (Exact `diff -u`; the second hunk has one context line before the `-` line.)

- **Script / flag status.** **EXISTS + APPLIED** — `07_train_docgraph.py`
  sha256 `83c9da74c24466eee0c27eda89ab039c9090f84df3394fa85a9eba790114ad01`;
  `--zero_boxes` exists. Job j79 **DONE and verified** (trained/evaluated on
  Kaggle; notebook status ERROR was only the local scoring-cell relative-path
  bug; output pulled and rescored locally).
- **Decision rule (written before the run; same bands as j66–j68).** Let
  G = EM(j20) − EM(j22) = 56.53 − 45.26 = **+11.27 pp** (seed-0 shuffle gap;
  2-seed mean +11.09) and Gx = EM(j79) − EM(j22). **COLLAPSE** if Gx ≤ 0.25·G
  (= +2.82 pp); **PARTIAL** if 0.25·G < Gx < 0.75·G (= +8.45 pp); **HOLD** if
  Gx ≥ 0.75·G. Always report paired official ΔEM, exact McNemar p and
  bootstrap 95% CI; no significance gate (descriptive).
- **Measured result.** Official EM **45.86** / F1 **53.82** (n = 1668; span
  46.79/60.57, multi-span 60.37/77.01, arithmetic 40.53/40.53, count
  46.88/46.88). Gx = 45.86 − 45.26 = **+0.60 pp ≤ +2.82 → COLLAPSE**.
  Paired official: j22 → j79 **+0.60 pp** (p = 0.5840, CI [−1.38, +2.52]);
  j20 → j79 **−10.67 pp** (p < 0.0001, CI [−12.95, −8.39]); j68 → j79
  **−7.67 pp** (p < 0.0001, CI [−9.71, −5.64], diagnostic). Zeroing boxes
  removes the shuffle gain; branch closed: no rerun, no seed-1 zero_boxes job.
- **Expected outputs (produced).**
  `out/j79_dg_shuf_zerobox_s0_posthoc/{args.json, eval_dev.json,
  adapter_model.safetensors, adapter_config.json, egpre.pt, train_state.pt,
  README.md, last/}`; local official rescore
  `/tmp/opencode/j79_check/eval_dev.official.local.json`; small archive
  `/home/adithiya/Downloads/j79_dg_shuf_zerobox_s0_posthoc_small.zip`
  (sha256 `e389bd38aabacb0482b089d8af1f50cf0f90bedecaade9fa77160d0015c280a4`)
  includes `eval_dev.official.json`.
- **Scoring.** Official scorer:
  `python scripts/09_official_eval.py --gold .official/tatqa_dataset_dev.json --eval <baseline-eval-dev.json> --eval2 <j79-eval-dev.json> --out <pair.json>`
  for baseline j22 (and j20/j68 diagnostics); single-run official summary:
  `python scripts/09_official_eval.py --gold .official/tatqa_dataset_dev.json --eval <j79-eval-dev.json> --out out/j79_.../eval_dev.official.json`.
- **GPU hours.** **UNKNOWN: read from Kaggle version page** (not captured in
  this ledger). Log-derived, not a ledger entry: ~4,778 s train + 411 s eval
  ≈ 1.44 h. Planned hours: not planned (post-hoc). Do not rerun.

- **Shuffle ablation table (Table 7b, scored 2026-12-22; DONE).** Official
  scorer `09_official_eval.py`, n = 1668, dev only; baseline first in every
  pair. Baselines: j22 (s0) 45.26 / 53.16; j23 (s1) 47.48 / 55.13. Clean
  DocGraph shuffle: j20 (s0) 56.53 / 64.23; j21 (s1) 58.39 / 65.33. Records
  in `results/table7b/`.
  | seed | job | condition | EM / F1 | ΔEM vs baseline (p, 95% CI) | ΔEM vs clean DG (p, 95% CI) |
  |---|---|---|---|---|---|
  | 0 | j66 | no_graph | 51.50 / 59.39 | +6.24 (p=1.3e-8, [+4.08, +8.39]) | −5.04 (p=9.3e-7, [−7.01, −3.00]) |
  | 0 | j67 | no_vision | 55.22 / 62.73 | +9.95 (p<0.0001, [+7.61, +12.29]) | −1.32 (p=0.1978, [−3.18, +0.60]) |
  | 0 | j68 | no_graph+no_vision | 53.54 / 61.49 | +8.27 (p<0.0001, [+6.06, +10.49]) | −3.00 (p=0.0033, [−4.98, −1.08]) |
  | 1 | j73 | no_graph | 54.38 / 62.30 | +6.89 (p<0.0001, [+4.74, +9.11]) | −4.02 (p<0.0001, [−5.76, −2.28]) |
  | 1 | j74 | no_vision | 55.88 / 63.44 | +8.39 (p<0.0001, [+6.12, +10.67]) | −2.52 (p=0.0056, [−4.26, −0.78]) |
  | 1 | j75 | no_graph+no_vision | 54.92 / 62.38 | +7.43 (p<0.0001, [+5.28, +9.65]) | −3.48 (p=0.0002, [−5.28, −1.68]) |
  Every ablation keeps part of the shuffle gain over the baseline yet stays
  below clean DocGraph shuffle; no_vision alone is closest (s0 −1.32 ns,
  s1 −2.52). j66/j67 notebook runs errored only at their in-notebook
  scoring cell (relative `out/...` path after `cd`; no `_small.zip` was
  written); training + `eval_dev.json` completed and the args-diff check
  passed; their `eval_dev.json` were pulled from Account A outputs
  (`kaggle kernels output adithiyab/j66-dg-shuf-nograph-s0-posthoc`, same
  for j67, `--page-size 200 --file-pattern 'eval_dev\.json$'`) and scored
  locally with the pinned official scorer. `eval_dev.json` sha256:
  j66 `cc02b509…09cc3`, j67 `9e184865…d458e`.

### Post-hoc 3 — Fair VLM: table/OCR-text input and Qwen2-VL zero-shot row (needs approval; scripts MISSING)

- **Goal.** Make the patch-VLM comparison fair (give it table text or OCR text
  as well as the table image) and add a scored Qwen2-VL-2B zero-shot row.
- **Why it matters for the paper.** j48 (48.38 EM / 56.22 F1) sees only the
  512-px table image + paragraphs + question; it does not receive table text,
  so it is not yet a fair table-comprehension VLM baseline. Qwen2-VL is the
  above-2B cost/accuracy reference for RQ5. Gate 4 already passed from j49
  prefill timings; this is a post-hoc fairness addition, not a Gate change.
- **Source script / source `args.json`.** `14_train_patch_vlm.py` (args from
  `out/j48_vlm_finetune/args.json`) and `15_benchmark.py` for the Qwen2-VL
  row (CLI recorded in `benchmark.json.meta.args`); new cache/eval scripts
  MISSING (listed below). No `args.json` exists for the missing scripts.
- **Check result on `14_train_patch_vlm.py`.** It **cannot** take OCR/table
  text: docstring lines 3–9 say "Table text is NOT given to this model (the
  table is an image)"; `vlm_text()` (lines 73–79) uses only `HEAD` + optional
  paragraph text + question; `train_inputs()` and eval feed the processor
  `[prompt, image]` only. There is no table-text cache for TAT-QA and no
  input-mode flag. `args.json` already writes `vars(a)` (lines 211–212), so
  future flags would be recorded automatically.
- **Qwen2-VL row check.** **EXISTS in `15_benchmark.py`** (`SYSTEMS` includes
  `qwen2vl`; `bench_qwen_vl`; `--qwen_vl_model` default
  `Qwen/Qwen2-VL-2B-Instruct`; `--qwen2vl_eval`; `gen_extra` timing). It is
  timing-only unless a verified official JSON is supplied; no script/job
  exists to generate Qwen2-VL dev predictions or an official JSON. **MISSING:
  the evaluation script/job.**
- **Missing scripts / flags (all need your approval before writing).**
  1. **`16_table_text_cache.py` — MISSING.** CPU script: build a deterministic
     TAT-QA table-text cache per split (e.g. `data/table_text/{split}.jsonl`,
     keyed by uid, row-major cell text; optional OCR variant via Tesseract on
     rendered tables), with a sha256 recorded for reproducibility.
  2. **`18_eval_qwen2vl.py` — MISSING.** CPU/GPU one-off (needs GPU to run):
     zero-shot Qwen2-VL-2B-Instruct on dev with the same prompt content,
     greedy, writing `eval_dev.json` in the standard `samples[{uid,q,gold,raw,pred}]`
     schema; score with `09_official_eval.py --gold .official/tatqa_dataset_dev.json --eval <eval_dev.json> --out <eval_dev.official.json>`.
  3. **`14_train_patch_vlm.py` input mode — MISSING (edit, not new file).**
     Add `--input_mode {image,image+table_text,image+ocr_text}` plus
     `--table_text_cache <path>` / `--ocr_text_cache <path>`; extend
     `vlm_text()` and the train/eval processors; record the cache path +
     sha256 in `args.json` (new fields; old j48 `args.json` unchanged).
     Same frozen protocol as j48: LR 2e-4, 2 epochs, bs 2, grad_accum 8,
     rank 16, image 512 px, eval_bs 8, 96 new tokens, official scorer.
  4. **OCR-text cache — MISSING.** `11_ocr_calib.py` only calibrates OCR on
     12 tables and is not a per-cell cache; a future `16_table_text_cache.py --ocr`
     (or separate cache script) must produce it.
  5. **Projected new jobs (proposed IDs, not approved, no GPU yet):**
     `j80_patch_vlm_tabletext_s0_posthoc` (image + table text) and
     `j81_qwen2vl_zeroshot_posthoc` (Qwen2-VL dev eval); if OCR text mode is
     approved, `j82_patch_vlm_ocrtext_s0_posthoc`. Commands would be:
     `python scripts/16_table_text_cache.py --split train --out data/table_text/train.jsonl`
     (and dev), then
     `python scripts/14_train_patch_vlm.py --model HuggingFaceTB/SmolVLM-500M-Instruct --input_mode image+table_text --table_text_cache data/table_text/train.jsonl --out /kaggle/working/out/j80_patch_vlm_tabletext_s0_posthoc ...`,
     and `python scripts/18_eval_qwen2vl.py --split dev --out /kaggle/working/out/j81_qwen2vl_zeroshot_posthoc/eval_dev.json`.
- **Exact fields to change (future, not applied).** New CLI flags and
  `args.json` fields above; `15_benchmark.py` needs no change for Qwen2-VL
  once `--qwen2vl_eval <official.json>` is passed (the j78 Cell 7 check that
  `qwen2vl.official is None` applies only to the existing j78 run; it would
  change for this new run).
- **Script / flag status.** `14` table/OCR input **MISSING**; table-text
  cache **MISSING**; OCR-text cache **MISSING**; Qwen2-VL eval script/job
  **MISSING**; `15_benchmark.py` Qwen2-VL benchmark row **EXISTS**.
- **Decision rule (written before any run).** Do not report j48 as a fair
  table-reading VLM; report image-only j48, image+table-text, and (if run)
  image+OCR-text rows together under the same frozen protocol and official
  scorer. A fair-VLM claim requires the table-text cache sha256 recorded,
  the same 2-epoch protocol and a verified official JSON. Qwen2-VL enters RQ5
  only with a verified official JSON; otherwise its row stays `official: null`.
  No missing script is written or run without explicit approval.
- **Expected outputs (future).** `data/table_text/{split}.jsonl` cache;
  new adapter + `eval_dev.json` + `eval_dev.official.json`;
  Qwen2-VL `eval_dev.json` + `eval_dev.official.json`; optional
  `benchmark.json` row with a non-null Qwen2-VL official entry.
- **Scoring.** Official scorer only; for paired comparisons baseline in
  `--eval` (e.g. j00e or j48) and new run in `--eval2`; single-run official
  summary with `--eval <new> --out <new>/eval_dev.official.json`.
- **GPU hours.** **UNKNOWN: read from Kaggle version page** (no approved run
  yet; cache construction is CPU, 0 GPU). Planned hours: none in
  ROADMAP/JOBS (post-hoc; requires separate approval).

### Post-hoc 4 — End-to-end generate() latency/memory in `15_benchmark.py` (APPLIED; j78 DONE 2026-12-22)

- **Goal.** Add end-to-end greedy `generate()` latency (p50/p95, ms),
  throughput and peak GPU memory for all five benchmark systems, alongside
  the existing prefill-only Gate 4 timing.
- **Why it matters for the paper.** Prefill-only latency understates decode
  cost; the efficiency claim (RQ5 / Gate 4) needs generation time and peak
  memory on the same deterministic 200 dev questions.
- **Source script / source `args.json`.** `15_benchmark.py`
  (sha256 `4210c8a117e44a3eb6f902762a9b5b6b85c7ec39b82f431b317c9a1149151e95`);
  `benchmark.json` records its CLI in `meta.args` (via `"args": vars(a)`);
  setup from j49 (`HANDOFF_PHASE_E.md` §10) / j78 Cells 5–6. No external
  `args.json` copy exists for benchmark jobs.
- **Exact fields to change (applied).** No CLI flag changes. Added constant
  `NEW_TOKENS = 96`; meta fields `max_new_tokens: 96`, `generate_timing`,
  updated `memory` description; per-system row fields
  `generate_latency_ms` `{n, mean, p50, p95, min, max}` (ms),
  `generate_throughput_samples_per_s`, `generate_peak_allocated_gb`,
  `generate_peak_reserved_gb`, `generate_max_new_tokens: 96`,
  `generate_timing`.
- **Script / flag status.** **EXISTS + APPLIED** (approved 2026-12-20;
  `py_compile` OK, `--help` OK). j78 run **PENDING** — blocked only on
  uploading `/home/adithiya/Downloads/doc/docgraph-vlm-v2.zip` (sha256
  `9512bcf7eca98b9aa8160c6458b50786788b281c6301ba418585ed6437bfec6e`,
  144,043 B) as a new `docgraph-v2-code` version (delete old files first;
  current dataset holds the old unzipped tree) — **run DONE 2026-12-22,
  see Result below**.
- **FULL diff applied to `15_benchmark.py`** (vs the pre-patch backup
  `/home/adithiya/doc_backup_2026-12-20/15_benchmark.py`):
  ```diff
  --- a/scripts/15_benchmark.py
  +++ b/scripts/15_benchmark.py
  @@ -57,6 +57,7 @@
   DG_HEAD = ("Answer the question using the table and text. Give the answer; "
              "after '|' give the scale if there is one.\n")
   SYSTEMS = ["structured", "flat", "docgraph", "patch_vlm", "qwen2vl"]
  +NEW_TOKENS = 96  # matches the 04/07/14 eval generation cap
   
   
   # ---------------------------------------------------------------- small helpers
  @@ -355,6 +356,45 @@
       return lat, _mem(torch)
   
   
  +def timed_generate(torch, items, to_gpu, generate, warmup, dtype):
  +    for i in range(warmup):
  +        g = to_gpu(items[i % len(items)])
  +        torch.cuda.synchronize()
  +        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
  +            generate(g)
  +        torch.cuda.synchronize()
  +        del g
  +    gc.collect()
  +    torch.cuda.empty_cache()
  +    torch.cuda.synchronize()
  +    torch.cuda.reset_peak_memory_stats()
  +    lat = []
  +    for it in items:
  +        g = to_gpu(it)
  +        torch.cuda.synchronize()          # H2D done, not timed
  +        t0 = time.perf_counter()
  +        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
  +            generate(g)
  +        torch.cuda.synchronize()
  +        lat.append(time.perf_counter() - t0)
  +        del g
  +    torch.cuda.synchronize()
  +    return lat, _mem(torch)
  +
  +
  +def gen_extra(lat, mem, ntok):
  +    return {
  +        "generate_latency_ms": _stats([1000.0 * x for x in lat]),
  +        "generate_throughput_samples_per_s": round(len(lat) / max(sum(lat), 1e-9), 3),
  +        "generate_peak_allocated_gb": mem["peak_allocated_gb"],
  +        "generate_peak_reserved_gb": mem["peak_reserved_gb"],
  +        "generate_max_new_tokens": ntok,
  +        "generate_timing": ("end-to-end greedy generate() until EOS or "
  +                            "max_new_tokens; batch size 1; fp16 autocast; "
  +                            "CPU preprocessing/H2D excluded"),
  +    }
  +
  +
   def finish_row(name, label, mode, model_name, precision, params_total,
                  params_trainable, items, lat, mem, official, notes, extra=None):
       lat_ms = [1000.0 * x for x in lat]
  @@ -417,7 +457,12 @@
           except TypeError:
               model(**g, use_cache=False)
   
  +    def gen(g):
  +        model.generate(**g, max_new_tokens=NEW_TOKENS,
  +                       do_sample=False, pad_token_id=tok.pad_token_id)
  +
       lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
  +    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
       total = sum(p.numel() for p in model.parameters())
       trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
       mode = "fine-tuned (LoRA)" if loaded else "fresh-init timing-only"
  @@ -428,7 +473,8 @@
                         "fp16 weights, fp16 autocast (LoRA fp32)",
                         total, trainable, items, lat, mem, official, notes,
                         extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
  -                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"]})
  +                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
  +                             **gen_extra(glat, gmem, NEW_TOKENS)})
   
   
   def bench_docgraph(a, selected, dg_by, metas, graphs, adapter, egpre_path,
  @@ -529,7 +575,7 @@
                   out[k] = v.to("cuda")
           return out
   
  -    def forward(g):
  +    def prompt_emb(g):
           feat = siglip(g["pixel"].unsqueeze(0))
           text_emb = mean_pool(g["text_ids"], g["text_masks"])
           nodes = g["text_ids"].size(0)
  @@ -545,7 +591,10 @@
           keep = (nm >= 0).unsqueeze(-1).to(z_tok.dtype)
           ctx_emb = ctx_emb + z_tok * keep
           tail = embed_ids(g["tail_ids"])
  -        emb = torch.cat([head, ctx, ctx_emb, tail], dim=0).unsqueeze(0)
  +        return torch.cat([head, ctx, ctx_emb, tail], dim=0).unsqueeze(0)
  +
  +    def forward(g):
  +        emb = prompt_emb(g)
           L = emb.size(1)
           att = torch.ones(1, L, dtype=torch.long, device="cuda")
           pos = torch.arange(L, dtype=torch.long, device="cuda").unsqueeze(0)
  @@ -556,7 +605,15 @@
               model(inputs_embeds=emb, attention_mask=att, position_ids=pos,
                     use_cache=False)
   
  +    def gen(g):
  +        emb = prompt_emb(g)
  +        att = torch.ones(1, emb.size(1), dtype=torch.long, device="cuda")
  +        model.generate(inputs_embeds=emb, attention_mask=att,
  +                       max_new_tokens=NEW_TOKENS, do_sample=False,
  +                       pad_token_id=tok.pad_token_id)
  +
       lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
  +    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
       total = (sum(p.numel() for p in model.parameters())
                + sum(p.numel() for p in siglip.parameters())
                + sum(p.numel() for p in egpre.parameters()))
  @@ -572,13 +629,15 @@
                         mode, a.base_model, "fp16 weights/autocast (LoRA+EGPRE fp32)",
                         total, trainable, items, lat, mem, official, notes,
                         extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
  -                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"]})
  +                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
  +                             **gen_extra(glat, gmem, NEW_TOKENS)})
   
   
   def bench_vlm(a, selected, adapter, official, torch, dtype):
       vlm14 = _load_module("vlm14", "14_train_patch_vlm.py")
       processor = vlm14.load_processor(a.vlm_model, a.image_size)
       image_tok = _image_token_id(processor)
  +    tok = processor.tokenizer
       items = []
       for s in selected:
           img = vlm14.open_image(s["img"])
  @@ -611,7 +670,12 @@
           except TypeError:
               model(**g, use_cache=False)
   
  +    def gen(g):
  +        model.generate(**g, max_new_tokens=NEW_TOKENS, do_sample=False,
  +                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
  +
       lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
  +    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
       total = sum(p.numel() for p in model.parameters())
       trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
       mode = "fine-tuned (LoRA)" if loaded else "zero-shot"
  @@ -624,7 +688,8 @@
                         mode, a.vlm_model, "fp16 weights/autocast (LoRA fp32)",
                         total, trainable, items, lat, mem, official, notes,
                         extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
  -                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"]})
  +                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
  +                             **gen_extra(glat, gmem, NEW_TOKENS)})
   
   
   def bench_qwen_vl(a, selected, official, torch, dtype):
  @@ -667,7 +732,11 @@
           except TypeError:
               model(**g, use_cache=False)
   
  +    def gen(g):
  +        model.generate(**g, max_new_tokens=NEW_TOKENS, do_sample=False)
  +
       lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
  +    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
       total = sum(p.numel() for p in model.parameters())
       notes = ["zero-shot above-2B reference (not evaluated here)",
                "dynamic Qwen2-VL image resolution",
  @@ -677,7 +746,8 @@
                         "fp16 weights, fp16 autocast", total, 0,
                         items, lat, mem, official, notes,
                         extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
  -                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"]})
  +                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
  +                             **gen_extra(glat, gmem, NEW_TOKENS)})
   
   
   def _open_image(path):
  @@ -826,12 +896,17 @@
           "n_samples": None,
           "use_cache": False,
           "logits_to_keep": 1,
  +        "max_new_tokens": NEW_TOKENS,
           "autocast_dtype": a.dtype,
           "timing": ("torch.cuda.synchronize around one prefill forward; CPU "
                      "tokenization/image preprocessing and H2D excluded"),
  +        "generate_timing": ("torch.cuda.synchronize around one greedy generate() "
  +                            "call to EOS or max_new_tokens; batch size 1; CPU "
  +                            "tokenization/image preprocessing and H2D excluded"),
           "memory": ("load_peak_* = peak after loading one system (before warmup); "
                      "peak_* = max allocated/reserved after warmup, reset before the "
  -                   "timed loop (weights + prefill activations)"),
  +                   "timed prefill loop; generate_peak_* = max allocated/reserved "
  +                   "after the generate warmup, reset before the timed generate loop"),
           "weights": {
               "structured_adapter": adapters["structured"] or None,
               "flat_adapter": adapters["flat"] or None,
  @@ -873,6 +948,8 @@
               rows.append(row)
               print(f"\n[{name}] {row['mode']} | p50 {row['latency_ms']['p50']} ms "
                     f"p95 {row['latency_ms']['p95']} ms | "
  +                  f"gen p50 {row.get('generate_latency_ms', {}).get('p50')} ms "
  +                  f"gen peak {row.get('generate_peak_allocated_gb')} GB | "
                     f"prompt {row['prompt_tokens']['mean']} tok | "
                     f"peak {row['peak_allocated_gb']} GB | "
                     f"EM {None if not row['official'] else row['official']['EM']}",
  ```
  (The diff also adds `tok = processor.tokenizer` in `bench_vlm`; shown in
  the source. All other lines are context.)
- **Does `model.generate` work for the DocGraph row?** Structurally yes:
  `bench_docgraph` defines `prompt_emb(g)` which runs frozen SigLIP + EGPRE,
  builds the custom embedding tensor `emb = cat([head_emb, ctx(16 tokens),
  embed_ids(ctx_ids) + z_tok*keep, tail_emb], dim=0).unsqueeze(0)`, then
  `gen(g)` calls `model.generate(inputs_embeds=emb, attention_mask=att,
  max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)`. The
  transformers decoder-only path accepts `inputs_embeds` for generation and
  returns only newly generated tokens; `timed_generate` times that call and
  does not need to decode text. Runtime confirmation is j78 Cell 5b smoke
  (2 samples, `--allow_fresh`) then Cell 6 full run; if it fails, report
  generate timing missing and keep the prefill Gate 4 read (do not treat
  fresh-init rows as paper evidence).
- **What is still missing.** (1) j78 full run and its `benchmark.json`; (2) a
  Qwen2-VL official JSON (so `qwen2vl.official` is `null` by design in j78;
  no Qwen2-VL EM/F1 is claimed here); (3) generate timing is timing-only, no
  accuracy claim from generated text; (4) full run must use no
  `--allow_fresh`, run alone on its GPU, with the new package version.
- **Decision rule (written before the run).** Record generate p50/p95 and
  generate peak memory for the same 200 dev questions for all five systems;
  j78 verifies `status=="complete"`, `errors==[]`, five ok rows and
  `generate_max_new_tokens==96`. Gate 4 stays the prefill Gate 4 PASS
  (read from verified official JSONs; j49); generate timing is an added
  efficiency diagnostic, not a new gate. If the generate path fails, keep
  the prefill read and report generate timing missing; never use
  fresh-init rows as paper claims; no rerun of j79; no `--allow_fresh` in
  the full run; run alone on that GPU.
- **Expected outputs.** `out/j78_efficiency_generate_s0_posthoc/benchmark.json`
  (5 rows: structured, flat, docgraph, patch_vlm, qwen2vl; each ok, with
  generate fields and null/non-null official as specified), refs official
  JSONs, and `j78_efficiency_generate_s0_posthoc_small.zip`.
- **Scoring.** Gate 4/EM/F1 from verified `09_official_eval.py` JSONs only:
  `--structured_eval` j00e, `--flat_eval` j09, `--docgraph_eval` j00f,
  `--patch_vlm_eval` j48; Qwen2-VL official JSON missing → `official: null`.
  Paired claims are scored separately with `09_official_eval.py` (`--eval`
  baseline, `--eval2` new run). Never `--allow_fresh` for paper runs.
- **GPU hours.** **UNKNOWN: read from Kaggle version page** (j78 not run
  yet). Planned: 0.5 h was planned for j49 in Phase G; j78 is a post-hoc
  benchmark re-run, not separately planned in ROADMAP/JOBS (wall estimate
  ~0.5–1 h from j49, an estimate, not logged).
- **Result (j78, 2026-12-22): DONE — VERIFIED.**
  `j78_efficiency_generate_s0_posthoc_small.zip` → `benchmark.json`
  (saved `results/j78/benchmark.json`): `status=complete`, `errors=[]`,
  `allow_fresh=false`, `split=dev`, `n_samples=200`, `warmup=20`,
  `max_new_tokens=96`, Tesla T4 ×2 (`gpu_count=2`), timestamp
  `2026-12-22T00:08:39Z`. All five rows `ok`; Qwen2-VL `official=null` by
  design. Official EM/F1 from the four `09_official_eval.py` refs:
  structured 70.50 / 77.82 (j00e), flat 69.36 / 76.54 (j09), DocGraph
  72.54 / 79.32 (j00f), patch-VLM 48.38 / 56.22 (j48).
  | system | prefill p50 ms | generate p50 ms | generate p95 ms | generate peak alloc GB | gen samples/s |
  |---|---|---|---|---|---|
  | structured | 76.13 | 898.28 | 2241.26 | 1.122 | 0.937 |
  | flat | 76.46 | 899.71 | 2257.97 | 1.122 | 0.933 |
  | docgraph | 101.53 | 914.73 | 2257.50 | 1.402 | 0.918 |
  | patch_vlm | 112.76 | 1321.46 | 2849.60 | 1.385 | 0.646 |
  | qwen2vl | 364.38 | 816.47 | 1770.69 | 4.743 | 1.060 |
  Gate 4 stays the prefill read: **PASS** (DocGraph EM 72.54 > patch-VLM
  48.38, Δ +24.16; p50 101.53 vs 112.76 ms, ratio 1.1105; p95 condition
  also true). Generate latency is timing-only, no accuracy claim from
  generated text. **GPU hours: UNKNOWN: read from Kaggle version page.**

### Post-hoc 5 — Extra datasets (FinQA, ConvFinQA, MultiHiertt) — FEASIBILITY ONLY (no GPU, no jobs yet)

- **Goal.** Decide whether the pipeline can be extended to FinQA, ConvFinQA
  and MultiHiertt, with a per-dataset feasibility assessment only.
- **Why it matters for the paper.** Generalization beyond TAT-QA/TAT-DQA is
  exploratory; because Gate 1 and Gate 3 failed and the paper's primary claim
  is efficiency + diagnostic, these datasets cannot change any gate result
  and must not delay j78, Phase H, Phase I or Phase J.
- **Source scripts / source `args.json`.** None exist for these datasets.
  Generic pieces reusable after adaptation: `02_render_tables.py` (rectangular
  grid renderer), `03_build_graph.py` (rectangular grid graph),
  `04_baseline_text.py`, `07_train_docgraph.py`, `14_train_patch_vlm.py`,
  `15_benchmark.py`; `09_official_eval.py` is TAT-QA-specific and is **not**
  reusable without a new official-scorer adapter. No source `args.json`.
- **Exact fields to change.** None today (feasibility only, no run); any
  future dataset loader/scorer settings are undefined until approval and
  must be recorded in `args.json` when written.
- **Jobs / inputs / time estimates / cell commands.** **None exist.** There
  are no approved jobs, inputs, GPU-hour estimates or notebook cells for
  these datasets; the only outputs so far are the engineering estimates
  below. Job layout/commands can only be written after this feasibility pass
  is approved and the dataset loader + official scorer prototype exists.
- **Feasibility table (engineering effort is an estimate, CPU only, not
  measured):**

  | dataset | rendering + cell boxes | graph build | answer format + scorer | what exists | what must be written | eng. days (est.) |
  |---|---|---|---|---|---|---|
  | **FinQA** (≈8.3k QA / ≈2.8k financial tables, reported; confirm pinned release) | Rectangular row tables + pre/post text; map source JSON to rendered table + normalized boxes; no source boxes guaranteed, so derive boxes from render geometry (02 approach) | 03 grid builder reusable once rendered; verify multi-row headers/flat serialization | Numeric / percentage answers with scale; gold programs and upstream official FinQA evaluator (pin commit) for numeric EM/execution accuracy; TAT-QA pipe-scale suffix format is not the same | Generic 02/03/04/07/14/15 trainers/benchmark; no loader or scorer | dataset pin/download; `finqa_to_rendered.py` (loader + prompt/evidence fields); `finqa_eval_adapter.py` wrapping upstream official scorer into per-question EM/F1; evidence/cell-mapping gate | **3–5** |
  | **ConvFinQA** (≈3.0k conversations / ≈14.1k QA turns, reported; confirm pinned release) | Same table renderer as FinQA per conversation; turn-level table reuse | Same graph as FinQA; conversation metadata | Per-turn answer/program; needs conversation history (prior Q/A turns) in prompt; upstream ConvFinQA evaluation (FinQA-style numeric scorer) | FinQA adapter reusable as base; none specifically for conversations | `convfinqa_to_rendered.py` expanding turns with history; conversation-aware prompt builder/eval loop (current trainers are single-turn); per-turn official scorer adapter | **+2–3 after FinQA** (5–8 standalone) |
  | **MultiHiertt** (≈10.4k questions / ≈2.5k tables, reported; confirm pinned release) | Hierarchical/multi-level headers and merged cells; multiple tables + text; 02 cannot render spans — need hierarchy-aware PNG + box extraction | 03 grid-only; need hierarchy-aware graph (HEADER_SPAN / row-col hierarchy edges, spans) | Numeric multi-step answers; official MultiHiertt evaluator (pin commit), normalization/adapter to per-question EM/F1 | Generic trainers only; no hierarchical renderer/graph | hierarchy renderer + boxes; hierarchy graph builder; loader/serializer; scorer adapter; evidence gate | **7–12** |

  Common work (all datasets): pinned download, schema validation, answer
  normalization, paired-stats wrapper around the upstream official scorer,
  benchmark integration: **2–3 days**. Total for all three: **≈12–20
  engineering days (estimate; CPU only, no GPU)**.
- **Script / flag status.** Dataset-specific scripts/flags: EXISTS = none;
  **MISSING** = all (nothing written; `09_official_eval.py` is TAT-QA-only). No
  extra-dataset phase exists in the pre-registered A0–I roadmap.
- **Decision rule (written before any run).**
  1. **Feasibility gate (CPU, before any GPU):** pinned data downloaded; loader
     renders tables and cell boxes; an evidence/cell-mapping prompt gate
     passes (same spirit as TAT-DQA: ≥95% cell mapping, ≥90% answers'
     evidence present); the upstream official scorer reproduces dev gold
     exactly under a wrapper. Only then propose a GPU pilot.
  2. **GPU go/no-go threshold (written before the pilot):** pilot = dev-only,
     1 seed per model (baseline text vs DocGraph) under the frozen fair
     protocol (2e-4 LR; any dataset-specific LR would need its own dev-only
     freeze written first; no test split). Official scorer; paired ΔEM per
     dataset. **GO only if pilot ΔEM ≥ +1.5 pp on ≥ 2 of 3 datasets**; then
     (and only then) a 3-seed confirmation may be proposed. Otherwise
     **NO-GO**: stop, report negative/null, no extra seeds or tuning.
  3. No GPU spend before this item is approved; no test-split access.
- **Recommendation (go/no-go).** **Conditional GO for a CPU-only FinQA
  feasibility prototype (3–5 engineering days) if you want generalization
  evidence; ConvFinQA only after FinQA works (+2–3 days); MultiHiertt NO-GO
  for now (7–12 days; needs a new hierarchy renderer + graph).** Overall
  recommendation: treat all three as optional and defer GPU work until the
  pilot threshold above; do not delay j78, Phase I or Phase J for them.
- **Expected outputs.** This feasibility memo only today; if approved later:
  loader/render cache, graph JSONL, official scorer adapter, pilot
  `eval_dev.json` + `eval_dev.official.json` per dataset and a paired-score
  record.
- **Scoring.** Per dataset's pinned upstream official scorer, wrapped into
  per-question EM/F1; paired comparisons use baseline in `--eval`, new run
  in `--eval2`; never the simplified scorer.
- **GPU hours.** **0 GPU** for feasibility. Future pilot jobs:
  **UNKNOWN: read from Kaggle version page** once defined; planned hours: none
  (post-hoc; requires approval).

- **FinQA pilot result (x00–x03, scored 2026-12-22 on Account B): DONE —
  NO-GO.** Dev-only (883 questions, 299 tables), seed 0, frozen LR 2e-4,
  pin commit `0f16e286…`, gold sha256 `a847fb7e…deee51`; test split never
  touched. Pinned official scorer `21_finqa_official_eval.py`; records in
  `results/finqa_pilot/`.
  | pair | baseline Exe / Prog acc | DocGraph Exe / Prog acc | Δ Exe (pp) | exact McNemar p | bootstrap 95% CI (pp) |
  |---|---|---|---|---|---|
  | clean: x00 → x01 | 60.36 / 55.72 | 57.87 / 53.68 | **−2.49** | 0.0428 (65 vs 43) | [−4.76, −0.23] |
  | shuffle: x02 → x03 | 32.50 / 29.22 | 35.45 / 32.84 | **+2.94** | 0.0606 (76 vs 102) | [+0.00, +5.89] |
  Rule: clean GO only if ΔEM ≥ +1.5 pp AND p < 0.05 → **FAIL** (negative);
  shuffle GO only if ΔEM ≥ +5 pp AND p < 0.05 → **FAIL** (+2.94, p=0.0606).
  Pilot stops here: no extra seeds, no tuning, no test split; ConvFinQA and
  MultiHiertt remain NO-GO. **Data note:** the baseline trainer (script 19)
  decoded the full `generate()` sequence, so x00/x02 `eval_dev.json`
  `prediction` values carried the prompt echo (`…\nProgram: <program>`);
  before scoring, everything up to the last `\nProgram:` marker was
  stripped (883/883 in x00 and x02, 0/883 in x01 and x03; every extracted
  string begins with a valid FinQA operator; raw files untouched). Future
  runs should slice `out[k][ids.shape[1]:]` in `19_finqa_train_baseline.py`.
  **GPU hours (4 jobs, Account B): UNKNOWN: read from Kaggle version page.**

### Post-hoc 6 — Phase F (1.5B scale): keep as is; add j40-probe-first gate

- **Goal.** Keep the pre-registered Phase F (j40–j47) unchanged and add an
  explicit gate that reads the real j40 runtime from its Kaggle version page
  before any other Phase F job is launched.
- **Why it matters for the paper.** Phase F is optional diagnostic
  compute; with Gate 1 failed it can only describe scaling, not overturn
  Gate 1. The j40 probe is the cheap timing stop/go.
- **Source script / source `args.json`.** `07_train_docgraph.py`
  (`j40_15b_probe`: `--model Qwen/Qwen2.5-1.5B-Instruct --max_train 20
  --epochs 1`), `04_baseline_text.py` for j41–j43/j47; source `args.json`:
  none yet (no Phase F job has run). Keep `JOBS.md` commands/flags unchanged.
- **Exact fields to change.** None to the model config. Record in the ledger:
  `j40` Kaggle version page logged GPU hours and `args.json`
  (`max_train: 20`, `epochs: 1`, model 1.5B). Existing Phase F fields:
  `--model Qwen/Qwen2.5-1.5B-Instruct`, `--grad_ckpt`, seeds 0/1/2, frozen
  LR 2e-4; j47 `--model HuggingFaceTB/SmolLM2-1.7B-Instruct --seed 0`.
- **Script / flag status.** Flags/scripts **EXISTS**; runs **MISSING** (all
  pending). j40 must run first and alone.
- **Decision rule (proposed; written before j40).**
  1. Run only `j40_15b_probe` first; immediately record its **logged GPU
     hours from the Kaggle version page** (not from a log), plus its exit
     status.
  2. If j40 fails (OOM/non-zero/no version-page log) → **stop Phase F**;
     report as not run.
  3. Let `T_proj` = projected full-run GPU hours for one DocGraph-1.5B seed,
     computed from j40's version-page logged time scaled to full train
     tables × 2 epochs (show the arithmetic).
  4. If `T_proj ≤ 7.0 h/run` → continue the pre-registered Phase F plan
     (baseline seeds 0–2, DocGraph seeds 0–2, j47) subject to remaining quota.
  5. If `7.0 < T_proj ≤ 12.0 h/run` → keep baseline seeds 0–2 and j47; reduce
     DocGraph-1.5B seeds 3→1 (only j44-equivalent seed 0; planned Phase F
     ≈15.2 h instead of 26.2 h).
  6. If `T_proj > 12.0 h/run` → drop DocGraph-1.5B entirely; at most run
     baseline seeds 0–2 + j47 only if remaining approved quota covers them
     plus the 20% buffer; otherwise drop Phase F and report as not run.
  7. If `T_proj > 18.0 h/run` or the projected Phase F total exceeds remaining
     approved GPU quota (incl. 20% buffer) → drop Phase F entirely; report
     not run. Gate 5 is read only if both baseline and DocGraph 1.5B rows
     exist; no architecture iteration and no test split.
- **Expected outputs.** j40 probe `args.json` / training log / version-page
  logged runtime; then whichever jobs the rule permits, each with
  `eval_dev.json` + `eval_dev.official.json`; a short Phase F decision record.
- **Scoring.** Official scorer on TAT-QA dev; baseline in `--eval`, new run
  in `--eval2`; same protocol as Gate 1 (3-seed mean if all seeds run; no
  claim from partial seeds beyond the rule).
- **GPU hours.** **UNKNOWN: read from Kaggle version page** (not run yet).
  Planned: Phase F **26.2 h** total (j40 0.3, j41–j43 6.9, j44–j46 16.5,
  j47 2.5); **≈15.2 h** if DocGraph seeds drop 3→1; baseline-only j40 +
  j41–j43 + j47 = 9.7 h. All figures are plan, not logged.

### Post-hoc 7 — Corrected ledger (logged vs planned, never mixed)

- **Goal.** Separate Kaggle version-page logged GPU hours from planned GPU
  hours for every phase/job; correct the earlier mixed estimate ledger.
- **Why it matters for the paper.** Compute claims and remaining quota must
  use logged runtime, never plan numbers; every unlogged GPU job stays
  visibly UNKNOWN.
- **Source script / source `args.json`.** None (ledger compiled from
  `JOBS.md`, `ROADMAP.md`, and job outputs; no `args.json` change).
- **Exact fields to change.** None (documentation ledger only).
- **Script / flag status.** **EXISTS** as this table; no script or flag
  changed. Logged cells are `UNKNOWN: read from Kaggle version page` until
  read (`n/a (CPU)` for CPU jobs; `n/a (local)` for Phase J).
- **Decision rule (written before any run).** Never sum or compare planned
  hours with logged hours; use version-page logged values only, `UNKNOWN`
  otherwise; non-ledger log/timestamp records are footnoted separately and
  cannot enter the paper as logged compute.
- **Expected outputs.** This ledger; future rows filled only from Kaggle
  version pages.
- **Scoring.** Not applicable (no model scoring; jobs' scores are recorded in
  their own sections).

Logged column = only **Kaggle version-page logged GPU hours**; write
**UNKNOWN: read from Kaggle version page** wherever not read (all GPU jobs
below), and `n/a (CPU)` for CPU-only jobs. Planned column = pre-registered
`JOBS.md`/`ROADMAP.md` plan (h); post-hoc jobs had no plan. Do not sum
planned into logged or vice versa.

| Phase | Job(s) | Status | Logged GPU h (Kaggle version page) | Planned GPU h (plan) |
|---|---|---|---|---:|
| A0 | j00a, j00b | done (LR sweep) | UNKNOWN: read from Kaggle version page (×2) | 0.8 + 0.8 |
| A0 | j00c, j00d | done (j00d eval JSON optional) | UNKNOWN: read from Kaggle version page (×2) | 1.7 + 1.7 |
| A0 | j00e, j00f (clean seed 0) | done | UNKNOWN: read from Kaggle version page (×2) | 0.8 + 1.7 |
| A | j01, j02, j04, j05 (clean seeds 1–2) | done | UNKNOWN: read from Kaggle version page (×4) | 1.7 + 0.8 + 0.8 + 1.7 |
| A | j03_ocr_calib | done | n/a (CPU) | 0.3 |
| B | j06, j07, j08 (flat DG s0–2) | done (Gate 1 FAIL) | UNKNOWN: read from Kaggle version page (×3) | 1.7 × 3 = 5.1 |
| B | j09, j10, j11 (flat base s0–2) | done (Gate 1 FAIL) | UNKNOWN: read from Kaggle version page (×3) | 0.8 × 3 = 2.4 |
| B (conditional) | j06b, j07b, j10b, j11b | not triggered / not run | — (no run) | 5.0 conditional (not part of 106.1) |
| C | j12–j13 dg char10; j14–j15 base char10 | done | UNKNOWN: read from Kaggle version page (×4) | 3.4 + 1.6 |
| C | j16–j17 dg char20; j18–j19 base char20 | done | UNKNOWN: read from Kaggle version page (×4) | 3.4 + 1.6 |
| C | j20–j21 dg shuf; j22–j23 base shuf | done | UNKNOWN: read from Kaggle version page (×4) | 3.4 + 1.6 |
| C | j24, j25, j26 (flat ablations) | done | UNKNOWN: read from Kaggle version page (×3) | 1.7 × 3 = 5.1 |
| D | j27–j34 (V1/V2 variants) | DROPPED (not run) | — (not run) | 11.8 cancelled (was in original 106.1) |
| E | j35, j35b (TAT-DQA parse / OCR gate) | done | n/a (CPU) | 0 GPU |
| E | j36, j37 (DG TAT-DQA s0–1) | done | UNKNOWN: read from Kaggle version page (×2) | 6.0 |
| E | j38, j39 (base TAT-DQA s0–1) | done (Gate 3 FAIL) | UNKNOWN: read from Kaggle version page (×2) | 6.0 |
| E | j39b, j39c (base/DG OCR s0) | done (secondary) | UNKNOWN: read from Kaggle version page (×2) | 6.0 |
| F | j40_15b_probe | pending — first | UNKNOWN: read from Kaggle version page | 0.3 |
| F | j41–j43 base 1.5B s0–2 | pending (j40 gate) | UNKNOWN: read from Kaggle version page (×3) | 6.9 |
| F | j44–j46 DG 1.5B s0–2 | pending (j40 gate) | UNKNOWN: read from Kaggle version page (×3) | 16.5 |
| F | j47 SmolLM2-1.7B s0 | pending (j40 gate) | UNKNOWN: read from Kaggle version page | 2.5 |
| G | j48_smoke, j49_smoke | done (engineering only) | UNKNOWN: read from Kaggle version page (×2) | ~0.1 each (not in 6.5) |
| G | j48_vlm_finetune | done verified (48.38 / 56.22) | UNKNOWN: read from Kaggle version page | 6.0 |
| G | j49_efficiency | done — Gate 4 PASS | UNKNOWN: read from Kaggle version page | 0.5 |
| H | j50–j52 dg low-data; j53–j55 base low-data | pending (code ready) | UNKNOWN (not run) | 1.8 + 0.9 = 2.7 |
| I | j56 (test split, once) | **DONE 2026-12-22** — 67.83 / 68.67 EM, Δ +0.84 pp, p = 0.3326 | UNKNOWN: read from Kaggle version page | 0.5 |
| J | j57–j65 (local RTX 4070 7B) | parked (after I; local) | n/a (local; not Kaggle) | not Kaggle (probe-dependent) |
| Post-hoc | j66, j67, j68 (shuffle ablations s0) | done | UNKNOWN: read from Kaggle version page (×3) | not planned (post-hoc) |
| Post-hoc | j73, j74, j75 (shuffle ablations s1) | done | UNKNOWN: read from Kaggle version page (×3) | not planned (post-hoc) |
| Post-hoc | j76, j77 (structured ablations s0) | done | UNKNOWN: read from Kaggle version page (×2) | not planned (post-hoc) |
| Post-hoc | j78 (generate benchmark) | done verified (complete, 5 ok rows) | UNKNOWN: read from Kaggle version page | not planned (post-hoc) |
| Post-hoc | j79 (zero_boxes shuffle s0) | done verified — COLLAPSE | UNKNOWN: read from Kaggle version page | not planned (post-hoc) |

Totals: original JOBS plan **106.1 h** (includes D 11.8 h, now dropped;
excluding D = 94.3 h). After A0/A/B/C/E/G are done, remaining plan
= **29.4 h** = optional F 26.2 + H 2.7 + I 0.5 (G j49 is complete; no
new planned hours). **Logged total: not summable — every GPU job is
`UNKNOWN: read from Kaggle version page`.** Non-ledger time records (not entered above; must be checked
against version pages before paper claims): j48 10071.9 s = 2.80 h commit log
(`results/phaseG/SUMMARY.md`); j36–j39 zip-timestamp runtimes 2 h 43 m /
2 h 37 m / 1 h 52 m / 1 h 43 m; j39b/j39c 1 h 47 m / 2 h 37 m; j79 internal
log ~1.44 h (4778 s train + 411 s eval); j35b OCR logs. Job IDs j69–j72
have no record in the current outputs and are not counted.

### Post-hoc 8 — Test split (Phase I, j56): unchanged; once, last, after all additions freeze

- **Goal.** Evaluate the frozen final configuration on the TAT-QA test split
  exactly once, after all Kaggle work and every addition above are frozen.
- **Why it matters for the paper.** The once-only test evaluation is the
  unbiased estimate; it must not be touched, tuned on, or used for any
  decision.
- **Source script / source `args.json`.** `09_official_eval.py` on the
  frozen test predictions; `data/tatqa_dataset_test_gold.json` (downloaded
  once for j56; do not touch again). No new source `args.json`; use the frozen model
  configuration (frozen LR 2e-4, dev-selected settings).
- **Exact fields to change.** None. Phase I stays `j56`, one run, after the
  final configuration freeze; `15_benchmark.py` refuses `--split test`;
  never use `--allow_fresh`; no config changes after this point.
- **Script / flag status.** `09_official_eval.py` EXISTS; j56 run **DONE
  2026-12-22** (once; no rerun).
- **Decision rule (written before the run).** j56 runs once and last among
  Kaggle jobs, only after (a) j78 is done, (b) Phase H/F decisions are
  closed, (c) items 1–7 here are frozen with no pending script/decision (if
  extra-dataset pilots were approved under item 5, they must also be frozen
  or explicitly excluded), and (d) the configuration is frozen. No seed
  changes, no tuning, no rerun after seeing test; report the result once
  whatever it is; Phase J local only after this.
- **Expected outputs.** Frozen test predictions for baseline and DocGraph,
  `eval_dev`-equivalent test JSONs, official test-gold JSON, paired
  baseline→DocGraph official readout, and the final test record.
  `15_benchmark.py --split test` remains blocked.
- **Scoring.** Official scorer with test gold:
  `python scripts/09_official_eval.py --gold data/tatqa_dataset_test_gold.json --eval <baseline-test.json> --eval2 <docgraph-test.json> --out <pair-test.json>`
  (baseline in `--eval`, new run in `--eval2`); n = official test gold.
- **Result (j56, 2026-12-22): DONE — ONCE.** Frozen structured seed-0 pair
  (`j00e` baseline vs `j00f` DocGraph), official test gold, n = 1663.
  Baseline **67.83 EM / 75.76 F1**; DocGraph **68.67 EM / 76.59 F1**;
  ΔEM **+0.84 pp**, exact McNemar p = **0.3326** (DocGraph-only 97,
  baseline-only 83), bootstrap 95% CI **[−0.72, +2.41] pp**. Positive but
  small and not significant; do not rerun or tune on test. Records:
  `results/phaseI/SUMMARY.md` and `results/phaseI/j56_test/`.
- **GPU hours.** Planned: **0.5 h** (JOBS.md Phase I). Logged:
  **UNKNOWN: read from Kaggle version page**.
