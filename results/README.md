# Results

Official TAT-QA dev scores for the 3-seed anchors, the v5.2 seed-0 post-hoc
controls (`j80`, `j81`), and the v5.3 post-hoc multi-seed replications
(`j82`–`j87`). All numbers come from the official scorer
(`code/scripts/09_official_eval.py`, which wraps the TAT-QA metric at pinned
commit `870accc41953dcde885aabeb963d94aabdc0fbc3`); no simplified scorer is used.

## Contents

| Path | What it is |
|---|---|
| `anchors/j00e_base_structured_s0/` | Structured text baseline, LoRA rank 16, seed 0 (dev EM 70.50 / F1 77.82). |
| `anchors/j02_base_structured_s1/` | Structured text baseline, LoRA rank 16, seed 1 (dev EM 69.36 / F1 76.32). |
| `anchors/j04_base_structured_s2/` | Structured text baseline, LoRA rank 16, seed 2 (dev EM 71.28 / F1 77.98). |
| `anchors/j00f_dg_structured_s0/` | Structured DocGraph, seed 0 (dev EM 72.54 / F1 79.32). |
| `anchors/j01_dg_structured_s1/` | Structured DocGraph, seed 1 (dev EM 72.24 / F1 79.13). |
| `anchors/j05_dg_structured_s2/` | Structured DocGraph, seed 2 (dev EM 72.12 / F1 79.01). |
| `anchors/j22_base_shuffle_s0/` | Shuffled text baseline, seed 0 (dev EM 45.26 / F1 53.16). |
| `anchors/j23_base_shuffle_s1/` | Shuffled text baseline, seed 1 (dev EM 47.48 / F1 55.13). |
| `anchors/j20_dg_shuffle_s0/` | Shuffled DocGraph, seed 0 (dev EM 56.53 / F1 64.23). |
| `anchors/j21_dg_shuffle_s1/` | Shuffled DocGraph, seed 1 (dev EM 58.39 / F1 65.33). |
| `j80_coord_text_s0/` | Post-hoc coordinate-text baseline: shuffled + `[rXcY]` true-layout tags, rank 16, seed 0 (63.91 / 71.33). |
| `j82_coord_text_s1/` | Post-hoc coordinate-text baseline, seed 1 (63.55 / 70.68). |
| `j83_coord_text_s2/` | Post-hoc coordinate-text baseline, seed 2 (62.71 / 69.96). |
| `j81_capacity_s0/` | Post-hoc capacity-matched baseline: structured, LoRA rank 57 (31,343,616 trainable), seed 0 (71.58 / 78.14). |
| `j84_capacity_s1/` | Post-hoc capacity-matched baseline, seed 1 (69.54 / 76.39). |
| `j85_capacity_s2/` | Post-hoc capacity-matched baseline, seed 2 (70.20 / 77.20). |
| `j86_dg_shuffle_s2/` | Post-hoc DocGraph shuffled, seed 2 (56.24 / 64.11). |
| `j87_base_shuffle_s2/` | Post-hoc text baseline shuffled, seed 2 (46.82 / 55.08). |
| `posthoc_paired_stats.json` | v5.2 seed-0 paired analyses from `analyze_posthoc.py` (kept unchanged). |
| `posthoc_compute.json` | Kaggle session start/end and log-span timing for `j80` and `j81`. |
| `runtimes_posthoc.csv` | Two derived rows (`j80` 1.6720 h, `j81` 1.5510 h). |
| `multiseed_paired_stats.json` | v5.3 3-seed paired analyses from `code/scripts/analyze_multiseed.py` (`numpy.default_rng(0)`, 10,000 resamples). |
| `multiseed_compute.json` | Kaggle log-span timing and package-logging notes for `j82`–`j87` (total `9.2488 h`). |
| `runtimes_multiseed.csv` | Six derived rows (`j82` 1.6712 h, `j83` 1.6463 h, `j84` 1.4670 h, `j85` 1.5500 h, `j86` 1.6071 h, `j87` 1.3072 h). |

## Post-hoc 3-seed results (dev only, n = 1,668, 278 tables)

All runs `j80`–`j87` were run after the frozen gates and once-only test
evaluation; they are **post-hoc / exploratory** on TAT-QA dev only and were not
run on the held-out test split (which remains +0.84 EM, p = 0.3326, one seed).

- **Coordinate-text baseline (`j80`, `j82`, `j83`; shuffled + true-layout
  `[rXcY]` prompt tags):** mean **63.39 EM** (SD 0.62) / 70.66 F1 (SD 0.69),
  vs plain shuffled baseline `j22`/`j23`/`j87` 46.52 EM (SD 1.14): **+16.87 EM**
  (seed t-CI [+13.03, +20.70], table-clustered CI [+14.13, +19.50], cluster
  p < 0.0002). Vs shuffled DocGraph `j20`/`j21`/`j86` 57.05 EM (SD 1.17):
  **+6.33 EM** (per-seed +7.37, +5.16, +6.47; seed t-CI [+3.56, +9.11],
  table-clustered CI [+3.94, +8.75], cluster p < 0.0002). Scoped to scrambled
  TAT-QA dev with true-layout tags; not tested on test, OCR tables, or other
  datasets.
- **Capacity-matched baseline (`j81`, `j84`, `j85`; structured, LoRA rank 57,
  31,343,616 trainable = 0.37% above DocGraph):** mean **70.44 EM** (SD 1.04) /
  77.24 F1 (SD 0.88), vs rank-16 baseline `j00e`/`j02`/`j04` 70.38 EM (SD 0.97):
  **+0.06 EM** (per-seed +1.08, +0.18, −1.08; seed t-CI [−2.63, +2.75],
  table-clustered CI [−1.08, +1.18], cluster p = 0.9252; 3.12% of the +1.92 EM
  gap). **The old v5.2 seed-0 claim that capacity explains most of the
  clean-input gap is not supported across 3 seeds.** DocGraph
  `j00f`/`j01`/`j05` (mean 72.30 EM, SD 0.22) averages **+1.86 EM** above
  rank-57 (per-seed +0.96, +2.70, +1.92; table-clustered CI [+0.70, +3.02],
  cluster p = 0.0014), but **DocGraph's clean-input advantage is not proven**
  because the 3-seed t-interval still includes zero ([−0.30, +4.02]).
- **Shuffle seed-2 replication (`j86`, `j87`):** DocGraph 56.24 vs baseline
  46.82 (+9.41 EM, exact McNemar p = 2.1e-15). Combined 3-seed
  `dg_shuf - base_shuf`: **+10.53 EM** (SD 0.99; seed t-CI [+8.08, +12.98],
  cluster p < 0.0002). The pre-v5.3 2-seed anchor remains +11.09 EM.

### Historical v5.2 seed-0 note

In v5.2 (seed 0 only), `j80` scored 63.91 EM (+18.65 vs `j22`, +7.37 vs `j20`)
and `j81` scored 71.58 EM (+1.08 vs `j00e`, 0.96 below `j00f`). Those seed-0
values are unchanged in `posthoc_paired_stats.json` and Table 40 of v5.3, but
the single-seed capacity interpretation no longer holds across 3 seeds.

### Package logging notes

`j82`–`j85` logged `torch 2.11.0+cu130`, `transformers 5.20.2`, `peft 0.21.2`,
and `accelerate 1.15.0`. `j86` and `j87` did not print package versions (they
emitted a `peft` warning referencing preinstalled `torchao 0.10.0`).

Each anchor folder carries `eval_dev.json` (raw per-question predictions) and
`eval_dev.official.json` (official summary) as stored for the original runs.
The two post-hoc controls were exported from their private Kaggle notebooks;
the `eval` and `gold` fields inside their JSON files still show the staging
paths `/kaggle/working/out/...` and `data/tatqa_dataset_dev.json`. Some anchor
files also retain local paths from the author's machine
(`/kaggle/working/...`, `/tmp/docwork/...`, `.official/...`). These are path
strings only; no credentials are present.

## Reproducing the paired statistics

From the repository root (after `pip install -r code/requirements.txt`; the
official metric files are fetched on first use):

```bash
python code/scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
    --eval results/j80_coord_text_s0/eval_dev.json
python code/scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
    --eval results/j81_capacity_s0/eval_dev.json
python code/scripts/analyze_posthoc.py --gold data/tatqa_dataset_dev.json \
    --model j00e=results/anchors/j00e_base_structured_s0/eval_dev.json \
    --model j00f=results/anchors/j00f_dg_structured_s0/eval_dev.json \
    --model j22=results/anchors/j22_base_shuffle_s0/eval_dev.json \
    --model j20=results/anchors/j20_dg_shuffle_s0/eval_dev.json \
    --model j80=results/j80_coord_text_s0/eval_dev.json \
    --model j81=results/j81_capacity_s0/eval_dev.json \
    --out results/posthoc_paired_stats.json
```

`data/tatqa_dataset_dev.json` is downloaded by `code/scripts/01_download_tatqa.py`.
