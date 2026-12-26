# LR freeze — fill before Phase A

Status: **FROZEN** (2026-12-16). Phase A may start.

Rule (pre-registered, §4a): for each model separately, choose the LR with the
highest **official dev EM** at `structured`, seed 0, 2 epochs. Ties go to the
lower LR. `--lr_egpre` is tied to `--lr` for DocGraph. No other hyperparameter
is tuned.

All three grid points must come from the v2 code (`--seed 0`). The earlier
unseeded 2e-4 runs are pilots and are not eligible.

## Results

| model | 1e-4 official EM | 2e-4 official EM | 4e-4 official EM | frozen LR |
|---|---|---|---|---|
| baseline (Qwen2.5-0.5B) | 69.42 (j00a) | **70.50** (j00e) | 69.66 (j00b) | **2e-4** |
| DocGraph-0.5B | 69.96 (j00c) | **72.54** (j00f) | 71.52 (j00d) | **2e-4** |

Official dev F1: baseline 1e-4 = 76.99, 2e-4 = 77.82, 4e-4 = 77.29;
DocGraph 1e-4 = 77.19, 2e-4 = 79.32, 4e-4 = 78.41 (all n=1668).

j00e and j00f used the fixed code (question uid in eval samples); both scored
all 1668 questions with no skipped-samples warning. They are also the clean
seed-0 results at the frozen LR: baseline 70.50, DocGraph 72.54 (+2.04 pp,
seed 0 only; this is the structured clean control, not Gate 1). Phase A
therefore runs only seeds 1–2 for each model.

j00c/j00d were rescored on 2026-12-16 with the fixed scorer
(`_order_ok` verified question-order fallback) from the same `eval_dev.json`;
all 1668 questions scored, no skipped samples. First pass (table uid in
samples, 6 duplicate `(q, gold)` pairs skipped) was 69.60/76.83 (j00c) and
71.22/78.11 (j00d). `07_train_docgraph.py` now writes the question uid
(fixed before j00f). Save this rescore output as
`results/a0/j00c_dg_lr1e4_s0.official.json` and
`results/a0/j00d_dg_lr4e4_s0.official.json`.

Job IDs: baseline j00a / j00e / j00b; DocGraph j00c / j00f / j00d.

## Freeze

- baseline LR: **2e-4**
- DocGraph LR: **2e-4**
- evidence (the three `OFFICIAL EM` lines per model, all n=1668):

```
baseline:
j00a 1e-4: OFFICIAL  EM 69.42  F1 76.99
j00e 2e-4: OFFICIAL  EM 70.50  F1 77.82
j00b 4e-4: OFFICIAL  EM 69.66  F1 77.29

DocGraph:
j00c 1e-4: OFFICIAL  EM 69.96  F1 77.19
j00f 2e-4: OFFICIAL  EM 72.54  F1 79.32
j00d 4e-4: OFFICIAL  EM 71.52  F1 78.41
```

Signed/date: frozen from the committed A0 runs, 2026-12-16.
