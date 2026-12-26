# DocGraph code

This directory contains the training and evaluation code used for the DocGraph
paper. The main experiments use Qwen2.5-0.5B-Instruct with LoRA on Kaggle Tesla
T4 GPUs; all data preparation steps are CPU-only.

## Layout

- `scripts/` — numbered pipeline scripts and shared modules (`docgraph_model.py`,
  `tatqa_utils.py`).
- `requirements.txt` — Python dependencies not already supplied by the Kaggle
  image (torch and torchvision are preinstalled there; do not reinstall them in
  the notebook unless needed).
- `docs/RUN_V2.md` — job notebook contract, GPU/Internet settings, and full
  command templates used for the main runs.
- `docs/JOBS.md`, `docs/ROADMAP.md`, `docs/LR_FREEZE.md` — historical job ledger,
  roadmap, and learning-rate freeze note from the project. They are included as
  provenance; some planned items in them were never run.
- `../protocol/PRE_REGISTRATION.md` — frozen pre-registration protocol
  (SHA-256 `5265ff793a630b5163a1c05271512a4fdef2347f52b3d095ac43caeb0073a956`).

## Setup

The scripts expect the working directory to be the package root, with a
`scripts/` subdirectory and a `data/` directory created by the downloader.

```bash
pip install -r requirements.txt
python scripts/00_check_env.py
python scripts/01_download_tatqa.py
```

On Kaggle, the image already contains torch, torchvision, transformers, peft and
accelerate. One environment quirk observed on 2026-12-22: the preinstalled
`torchao` 0.10.0 could break `peft` imports. The run notebooks remove it first
(`pip uninstall -y torchao`) and check the imports before continuing.

## Data preparation and prompt gate

```bash
python scripts/02_render_tables.py --split train --max_docs 0
python scripts/02_render_tables.py --split dev --max_docs 0
python scripts/03_build_graph.py --split train --max_docs 0
python scripts/03_build_graph.py --split dev --max_docs 0

# Prompt-consistency gate: structural, flat, shuffle and coordinate-shuffle
python scripts/08_check_cache.py --max_docs 20 --modes structured flat shuffle shuffle_rc
```

`02_render_tables.py` renders each table to a PNG and stores exact cell text and
box coordinates; `03_build_graph.py` builds the directional layout graph. The
prompt gate must pass before training. The coordinate-text baseline adds
`--serialize shuffle_rc`, which keeps the shuffled cell order and prefixes every
cell with its original zero-based row and column, e.g. `[r2c1] 2019`.

## Text baseline (Qwen2.5-0.5B-Instruct + LoRA)

Structured baseline (rank 16, the main baseline; j00e):

```bash
python scripts/04_baseline_text.py --serialize structured --lr 2e-4 --seed 0 \
    --epochs 2 --bs 2 --grad_accum 8 --eval_bs 16 \
    --out /kaggle/working/out/j00e_base_lr2e4_s0
```

Capacity-matched baseline (LoRA rank 57 = 31,343,616 trainable parameters,
0.37% above DocGraph; j81, post-hoc):

```bash
python scripts/04_baseline_text.py --rank 57 --serialize structured --lr 2e-4 \
    --seed 0 --epochs 2 --bs 2 --grad_accum 8 --eval_bs 16 \
    --out /kaggle/working/out/j81_base_rank57_s0
```

Coordinate-text baseline (shuffled order + `[rXcY]` prefixes; j80, post-hoc):

```bash
python scripts/04_baseline_text.py --serialize shuffle_rc --lr 2e-4 --seed 0 \
    --epochs 2 --bs 2 --grad_accum 8 --eval_bs 16 \
    --out /kaggle/working/out/j80_base_shuf_rc_s0
```

## DocGraph training

```bash
python scripts/07_train_docgraph.py --serialize structured --lr 2e-4 --lr_egpre 2e-4 \
    --seed 0 --epochs 2 --bs 2 --grad_accum 8 --no_grad_ckpt --eval_bs 16 \
    --log_every 50 --out /kaggle/working/out/j00f_dg_lr2e4_s0
```

Use `--serialize shuffle` for shuffled input. `07_train_docgraph.py` also has
post-hoc ablation flags used in the paper (`--no_graph`, `--no_vision`,
`--zero_boxes`, `--cell_mode replace`). Gate 2 variants (`--graph_bias`,
`--cell_visual`) were never implemented and are not present in this code.

## Official scoring

Every reported number uses the official TAT-QA metric via `09_official_eval.py`:

```bash
python scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
    --eval /kaggle/working/out/j80_base_shuf_rc_s0/eval_dev.json

# paired comparison (McNemar + paired bootstrap)
python scripts/09_official_eval.py --gold data/tatqa_dataset_dev.json \
    --eval out/j00e_base_lr2e4_s0/eval_dev.json \
    --eval2 out/j00f_dg_lr2e4_s0/eval_dev.json \
    --out out/pair.official.json
```

For the post-hoc controls (j80, j81), `analyze_posthoc.py` reproduces the
official-metric paired table, exact McNemar p-values, and question-level and
table-clustered bootstrap intervals from the included result files. The
original `canonical_stats.py` and `run_pairs.sh` named in the manuscript were
not present in the available workspace at release time; `paired_stats.py`,
`pooled.py` and `pooled_struct.py` are the related analysis utilities that were
preserved.

Other scripts support the paper's secondary experiments: TAT-DQA parsing and
training (`12_*`, `13_train_page.py`), patch-VLM fine-tuning and benchmarking
(`14_train_patch_vlm.py`, `15_benchmark.py`), OCR calibration
(`11_ocr_calib.py`), FinQA work outside this package, and the local 7B probe
(`17_phasej_7b.py`, probe/zero-shot only; no 7B results are claimed).

## Test-split protocol

The held-out TAT-QA test split was evaluated once, after configuration freeze,
for the seed-0 structured baseline and DocGraph models (job j56). See the
paper and `protocol/PRE_REGISTRATION.md`; test gold is public, so do not use it
for training or model selection. The evaluation notebook is in
`../notebooks/` along with the post-hoc baseline notebooks.
