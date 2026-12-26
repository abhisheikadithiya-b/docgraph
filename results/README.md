# Results

Official TAT-QA dev scores for the anchors and the two post-hoc baseline
controls added in manuscript v5.2. All numbers come from the official scorer
(`code/scripts/09_official_eval.py`, which wraps the TAT-QA metric at pinned
commit `870accc41953dcde885aabeb963d94aabdc0fbc3`); no simplified scorer is used.

## Contents

| Path | What it is |
|---|---|
| `anchors/j00e_base_structured_s0/` | Structured text baseline, LoRA rank 16, seed 0 (dev EM 70.50 / F1 77.82). |
| `anchors/j00f_dg_structured_s0/` | Structured DocGraph, seed 0 (dev EM 72.54 / F1 79.32). |
| `anchors/j22_base_shuffle_s0/` | Shuffled text baseline, seed 0 (dev EM 45.26 / F1 53.16). |
| `anchors/j20_dg_shuffle_s0/` | Shuffled DocGraph, seed 0 (dev EM 56.53 / F1 64.23). |
| `j80_coord_text_s0/` | Post-hoc coordinate-text baseline: shuffled cell order with `[rXcY]` prefixes, LoRA rank 16, seed 0 (dev EM 63.91 / F1 71.33; `args.json`, `eval_dev.json`, `eval_dev.official.json`). |
| `j81_capacity_s0/` | Post-hoc capacity-matched baseline: structured input, LoRA rank 57 (31,343,616 trainable parameters), seed 0 (dev EM 71.58 / F1 78.14; `args.json`, `eval_dev.json`, `eval_dev.official.json`). |
| `posthoc_paired_stats.json` | Paired analyses from `analyze_posthoc.py`: per-model official scores, exact McNemar p-values, question-level and table-clustered bootstrap 95% CIs. |
| `posthoc_compute.json` | Kaggle session start/end and log-span timing for j80 and j81 (persisted log streams). |
| `runtimes_posthoc.csv` | Same columns as `data/runtimes.csv`; two new derived rows (j80 1.6720 h, j81 1.5510 h). |

## Post-hoc results (single seed, dev, n = 1,668)

Both controls were run on 2026-12-26 after the frozen gates and the once-only
test evaluation; they are exploratory and do not change any gate outcome.

- **j80 coordinate-text baseline (shuffled order + `[rXcY]` prompt tags):**
  63.91 EM / 71.33 F1, versus 45.26 / 53.16 for j22 (+18.65 EM, McNemar
  p = 8.6e-45, table-clustered 95% CI [+15.47, +21.88]). It is also 7.37 EM
  **above** DocGraph j20 (56.53 EM; p = 2.1e-10, CI [+4.68, +10.07]). A
  prompt-level coordinate tag therefore beats the graph model under shuffled
  order.
- **j81 capacity-matched baseline (structured, LoRA rank 57, 31,343,616
  trainable = 0.37% above DocGraph):** 71.58 EM / 78.14 F1, versus 70.50 / 77.82
  for j00e (+1.08 EM, p = 0.2125, CI [-0.60, +2.76]). DocGraph j00f (72.54 EM)
  remains only +0.96 EM ahead (p = 0.296, CI [-0.66, +2.58]). Most of the
  clean-input gap is therefore consistent with adapter capacity.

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
