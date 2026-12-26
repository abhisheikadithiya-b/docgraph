# Kaggle notebooks

These are the exact private Kaggle notebooks used for the post-hoc baseline
controls and the once-only held-out test evaluation. Each notebook carries its
own `kernel-metadata.json` (renamed to `jXX-kernel-metadata.json` here so they
can coexist in one folder); on Kaggle the code file is the `.ipynb` beside it.

| Job | Notebook | Purpose |
|---|---|---|
| j56 | `j56-notebook.ipynb` | Once-only test-split evaluation of the frozen seed-0 structured baseline (`j00e`) and DocGraph (`j00f`), with official scoring and paired comparison. |
| j80 | `j80-base-shuf-rc-s0-posthoc.ipynb` | Post-hoc coordinate-text baseline: shuffled cell order with `[rXcY]` prefixes, Qwen2.5-0.5B + LoRA rank 16, seed 0. Runs the 160/160 prompt gate before training. |
| j81 | `j81-baseline-lora-rank-57-seed-0-post-hoc.ipynb` | Post-hoc capacity-matched baseline: structured input, Qwen2.5-0.5B + LoRA rank 57 (31,343,616 trainable parameters), seed 0. Runs the 120/120 prompt gate before training. |

All three use `enable_gpu: true`, `enable_internet: true`, `machine_shape:
NvidiaTeslaT4`, and attach `adithiyab/docgraph-v2-code` (the code package was
updated on 2026-12-26 with the `shuffle_rc` patch before j80/j81 were pushed).
The notebooks remove the preinstalled `torchao` package before importing PEFT,
matching the workaround used for j56.

The Kaggle dataset `adithiyab/docgraph-v2-code` and these notebooks are private
on Kaggle; the code needed to reproduce them is in `../code/`.
