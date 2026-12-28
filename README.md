<p align="center">
  <img src="assets/banner.png" alt="DocGraph — Row/column tags vs. graph encoder on scrambled TAT-QA dev (manuscript v5.3, 2026-12-27)" width="100%">
</p>

<p align="center">
  <a href="paper/DocGraph_Paper_v5.3.pdf"><img alt="Manuscript v5.3" src="https://img.shields.io/badge/manuscript-v5.3-0f766e?style=flat-square"></a>
  <a href="https://github.com/abhisheikadithiya-b/docgraph/actions/workflows/verify.yml"><img alt="Verify release" src="https://github.com/abhisheikadithiya-b/docgraph/actions/workflows/verify.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/abhisheikadithiya-b/docgraph/releases/tag/v5.3"><img alt="Release v5.3" src="https://img.shields.io/github/v/release/abhisheikadithiya-b/docgraph?style=flat-square&amp;label=release&amp;color=0f766e"></a>
  <a href="MANIFEST.sha256"><img alt="SHA-256 manifest" src="https://img.shields.io/badge/checksums-SHA--256-334155?style=flat-square"></a>
  <a href="code/requirements.txt"><img alt="Benchmark: TAT-QA" src="https://img.shields.io/badge/benchmark-TAT--QA-334155?style=flat-square"></a>
  <a href="#licence"><img alt="Licence: MIT (code) / CC BY 4.0 (paper)" src="https://img.shields.io/badge/licence-MIT%20%2B%20CC%20BY%204.0-22c55e?style=flat-square"></a>
</p>

<p align="center">
  <strong>Simple true-layout row/column prompt tags beat DocGraph on scrambled TAT-QA dev (3 seeds, post-hoc) —<br>
  the old seed-0 capacity claim is not supported across 3 seeds, and DocGraph's clean-input advantage is not proven.</strong>
</p>

---

## Overview

DocGraph is a research release on table question answering (TAT-QA). It asks
whether giving a small language model the geometry of a table's cells — their
bounding boxes and layout graph — helps it answer questions over financial
tables. This release contains the revised 58-page manuscript
**`paper/DocGraph_Paper_v5.3.pdf`** (version 5.3, dated 2026-12-27, SHA-256
`170c743967bd266476e58160681c50cb02b088281170d16cca282bba8a9a3f12`) alongside
the preserved 54-page **`paper/DocGraph_Paper_v5.2.pdf`**.

v5.3 replicates both post-hoc controls to 3 dev seeds (`j82`–`j85`), adds
seed 2 of shuffled DocGraph (`j86`) and shuffled text baseline (`j87`), updates
the run ledger (`46` of `62` records, `77.43 h`), and adds a 100-case error
analysis in Appendix I (**AI-labelled and AI-reviewed, not human-verified**;
no human review was performed).

> [!IMPORTANT]
> **Everything added in v5.2 and v5.3 (`j80`–`j87`) is post-hoc and exploratory,
> on TAT-QA dev only.** None of `j80`–`j87` were run on the held-out test split,
> which remains unchanged (`+0.84 EM`, `p = 0.3326`, one seed). The tags claim is
> scoped to **scrambled TAT-QA dev with true-layout row/column tags** — it has
> not been tested on test, OCR tables, or other datasets. The pre-registered
> primary claim (Gates 1 and 3) is **not supported**.

> [!NOTE]
> **`paper/DocGraph_Paper_v5.2.pdf` is preserved unchanged** (`a84bf2420a2c787f429121897c9f0d7f6b6bebd60f5cca18881730ca88d2d340`).
> Pre-registered outcomes, seed-0 results, and test-split results are unchanged.
> See [`CHANGELOG.md`](CHANGELOG.md) for the v5.3 summary and historical v5.2 diff.

## Key results

![Key results chart](assets/results.png)

Official TAT-QA dev scores, `n = 1,668` (`278` tables), seeds `0, 1, 2`. All
numbers come from the official TAT-QA scorer (`analyze_multiseed.py`, 10,000-
resample `numpy.default_rng(0)` bootstrap). Sample SD uses `ddof = 1`; `*` marks
post-hoc / exploratory runs added in v5.2/v5.3.

**Structured input (clean row order)**

| Runs | System | Trainable params | Seeds 0 / 1 / 2 EM | Mean EM (SD) | Mean F1 (SD) |
|---|---|---:|---|---:|---:|
| `j00e, j02, j04` | Text baseline (LoRA rank 16) | 8,798,208 | 70.50 / 69.36 / 71.28 | 70.38 (0.97) | 77.37 (0.92) |
| `j81*, j84*, j85*` | Capacity-matched baseline (LoRA rank 57, **post-hoc**) | 31,343,616 | 71.58 / 69.54 / 70.20 | 70.44 (1.04) | 77.24 (0.88) |
| `j00f, j01, j05` | DocGraph (LoRA rank 16) | 31,229,569 | 72.54 / 72.24 / 72.12 | 72.30 (0.22) | 79.15 (0.16) |

**Shuffled input (row order corrupted)**

| Runs | System | Trainable params | Seeds 0 / 1 / 2 EM | Mean EM (SD) | Mean F1 (SD) |
|---|---|---:|---|---:|---:|
| `j22, j23, j87*` | Shuffled text baseline (LoRA rank 16) | 8,798,208 | 45.26 / 47.48 / 46.82 | 46.52 (1.14) | 54.46 (1.12) |
| `j20, j21, j86*` | DocGraph, shuffled (LoRA rank 16) | 31,229,569 | 56.53 / 58.39 / 56.24 | 57.05 (1.17) | 64.56 (0.67) |
| `j80*, j82*, j83*` | Coordinate-text baseline, shuffled + `[rXcY]` true-layout tags (**post-hoc**) | 8,798,208 | 63.91 / 63.55 / 62.71 | 63.39 (0.62) | 70.66 (0.69) |

**Paired 3-seed comparisons (B − A, TAT-QA dev)**

| Comparison | Per-seed pp (0, 1, 2) | Mean (SD) | Seed 95% t-CI | Table-clustered 95% CI | Cluster p |
|---|---|---:|---|---|---:|
| `dg_struct - base_struct` | +2.04, +2.88, +0.84 | +1.92 (1.02) | [−0.63, +4.46] | [+0.80, +3.04] | 0.0004 |
| `cap - base_struct`* | +1.08, +0.18, −1.08 | +0.06 (1.08) | [−2.63, +2.75] | [−1.08, +1.18] | 0.9252 |
| `dg_struct - cap`* | +0.96, +2.70, +1.92 | +1.86 (0.87) | [−0.30, +4.02] | [+0.70, +3.02] | 0.0014 |
| `dg_shuf - base_shuf`* | +11.27, +10.91, +9.41 | +10.53 (0.99) | [+8.08, +12.98] | [+8.35, +12.75] | < 0.0002 |
| `coord - base_shuf`* | +18.65, +16.07, +15.89 | +16.87 (1.54) | [+13.03, +20.70] | [+14.13, +19.50] | < 0.0002 |
| `coord - dg_shuf`* | +7.37, +5.16, +6.47 | +6.33 (1.12) | [+3.56, +9.11] | [+3.94, +8.75] | < 0.0002 |

**Interpretation (v5.3, updated from v5.2).**
- **Scrambled-order tags control (TAT-QA dev, true-layout tags only).** Adding
  true-layout `[rXcY]` prompt tags beats DocGraph across all three post-hoc dev
  seeds (+6.33 EM mean, seed t-CI [+3.56, +9.11], table-clustered CI
  [+3.94, +8.75], cluster p < 0.0002; +16.87 EM vs plain shuffled baseline).
  This finding is scoped to scrambled TAT-QA dev with true-layout tags and is
  **not** established on test, OCR tables, or other datasets.
- **Clean-input capacity control (3-seed reversal of v5.2 seed-0 claim).** The
  old v5.2 seed-0 statement that adapter capacity explains most of the
  clean-input gap is **not supported across 3 seeds**: the rank-57 baseline
  (31.3M trainable) averages 70.44 EM vs 70.38 EM for rank-16 (+0.06 EM, seed
  t-CI [−2.63, +2.75], cluster p = 0.9252; 3.1% of the +1.92 EM gap). DocGraph
  averages +1.86 EM above rank-57 (cluster p = 0.0014), but **DocGraph's
  clean-input advantage is not proven** because the 3-seed t-interval still
  includes zero ([−0.30, +4.02]; held-out test remains +0.84 EM, p = 0.33, one
  seed).

## Pre-registered outcomes (unchanged from v5.1)

| Gate / result | Outcome | Detail |
|---|---|---|
| **Gate 1** — flat input | **Failed** | +0.92 EM against +3.00 required. The primary pre-registered claim is not supported. |
| **Gate 2** — graph-biased attention (V1) and cell-level visual cross-attention (V2) | **Not evaluated** | Both variants were dropped before running under the protocol's cut order; no Gate 2 result exists. |
| **Gate 3** — TAT-DQA | **Failed** | +1.49 EM against +3.00 required. |
| **Gate 4** — fine-tuned DocGraph vs fine-tuned patch-VLM (SmolVLM-500M) | **Passed, weak margin** | 72.54 vs 48.38 EM; median latency p50 103.73 vs 116.16 ms. The comparison is not like-for-like. |
| **Once-only held-out test** (j56, n = 1,663) | Reported once | Baseline 67.83 EM / 75.76 F1; DocGraph 68.67 EM / 76.59 F1; +0.84 EM, exact McNemar p = 0.3326, table-clustered 95% CI [−0.72, +2.41]. No rerun or tuning on test. |
| **Scrambled-order result** | Exploratory | +11.09 EM over the text baseline (2 seeds); DocGraph's gain disappears when cell box coordinates are zeroed. |

## How DocGraph works

![Architecture overview](assets/architecture.png)

DocGraph fuses three signals per table cell for a LoRA-tuned
Qwen2.5-0.5B-Instruct: (1) the mean input embedding of the cell's text tokens,
(2) a 3-layer relational graph attention encoder (8 heads, hidden size 512)
over the cell boxes with five edge types (right, down, left, up, header span),
and (3) frozen SigLIP-base-patch16-512 features with RoIAlign (7×7) per cell
box. A LayerNorm fusion gives one vector `z` per cell, and 16 learned queries
cross-attend over all vision patch tokens to produce global context vectors.
See Section 4 of the manuscript for the full construction and equations.

## What changed in v5.3

The v5.3 manuscript (`paper/DocGraph_Paper_v5.3.pdf`, 58 pages) keeps
`paper/DocGraph_Paper_v5.2.pdf`, all seed-0 results, all pre-registered gate
outcomes, and the once-only test-split result (`+0.84 EM`, `p = 0.3326`, one
seed) unchanged.

1. **Title and narrative scoped.** Title changed to *"Simple Row/Column Tags Beat
   a Graph Encoder on Scrambled TAT-QA Tables"* (dev-only, true-layout tags;
   not established on test, OCR tables, or other datasets).
2. **Capacity claim reversed across 3 seeds.** Adding `j84`/`j85` reverses the
   v5.2 seed-0 claim across abstract, introduction, discussion, limitations,
   conclusion, and this README: `cap - base_struct` is +0.06 EM (seed t-CI
   [−2.63, +2.75]), and `dg_struct - cap` is +1.86 EM (cluster p = 0.0014,
   seed t-CI [−0.30, +4.02] — DocGraph's advantage is not proven).
3. **Shuffle seed-2 replication (`j86`, `j87`) and Table 37 collision fix.**
   Pre-v5.3 2-seed shuffle anchor (+11.09 EM) stays alongside the 3-seed
   replication (+10.53 EM). Old post-hoc Table 37 is renumbered to Table 40 (so
   Table 37 uniquely names the page-25 test-split table); new page 42 adds
   Tables 41 and 42 for the 3-seed results.
4. **Compute ledger and package disclosure.** `46` of `62` job records have
   recorded times totaling `77.43 h` (`48.64 h` log-derived + `28.79 h`
   archive-derived; `16` UNKNOWN). `j82`–`j85` logged `torch 2.11.0+cu130`,
   `transformers 5.20.2`, `peft 0.21.2`, `accelerate 1.15.0`; `j86`/`j87` did
   not print package versions (emitted a `peft` warning about preinstalled
   `torchao 0.10.0`).
5. **Appendix I replaced (pages 51–54).** Replaces v5.2's "no manual error
   analysis" note with a 100-case stratified discordant error analysis labelled
   **AI-labelled and AI-reviewed, not human-verified** (pass 2 changed 5 labels,
   updated 42 reasons, and flagged 13 unclear/borderline cases; no human review
   was performed).
6. **Front matter cleaned.** Blank author, affiliation, contact, target venue,
   and submission ID without `"____"` or `"-"` placeholders.

### Prior release: v5.2 (historical)

Pre-registered results, gate outcomes, test results, and existing tables were
**not** changed in v5.2. Content changed on 15 pages (1, 3, 4, 22, 34, 36, 37,
38, 39, 40, 41, 43, 45, 46, 47), plus running headers and PDF metadata. See
[`CHANGELOG.md`](CHANGELOG.md) for both the v5.3 and historical v5.2 entries.

## Repository map

```text
.
├── paper/
│   ├── DocGraph_Paper_v5.3.pdf       # 58-page manuscript (v5.3), CC BY 4.0
│   ├── DocGraph_Paper_v5.2.pdf       # 54-page manuscript (v5.2, preserved), CC BY 4.0
│   └── LICENSE.md                    # CC BY 4.0 scope for papers + visual assets
├── protocol/PRE_REGISTRATION.md      # frozen pre-registration protocol
├── code/                             # training + evaluation scripts and docs
│   ├── scripts/                      # pipeline, model, eval, post-hoc & 3-seed stats
│   ├── docs/                         # run templates, job ledger, roadmap notes
│   └── requirements.txt
├── notebooks/                        # exact Kaggle notebooks: j56, j80, j81
├── results/                          # official/raw dev evals + paired stats
│   ├── anchors/                      # j00e, j00f, j01, j02, j04, j05, j20, j21, j22, j23
│   ├── j80_coord_text_s0/            # post-hoc coordinate-text baseline (seed 0)
│   ├── j81_capacity_s0/              # post-hoc capacity-matched baseline (seed 0)
│   ├── j82_coord_text_s1/            # post-hoc coordinate-text baseline (seed 1)
│   ├── j83_coord_text_s2/            # post-hoc coordinate-text baseline (seed 2)
│   ├── j84_capacity_s1/              # post-hoc capacity-matched baseline (seed 1)
│   ├── j85_capacity_s2/              # post-hoc capacity-matched baseline (seed 2)
│   ├── j86_dg_shuffle_s2/            # post-hoc DocGraph shuffled (seed 2)
│   ├── j87_base_shuffle_s2/          # post-hoc baseline shuffled (seed 2)
│   ├── posthoc_paired_stats.json
│   ├── posthoc_compute.json
│   ├── runtimes_posthoc.csv
│   ├── multiseed_paired_stats.json   # 3-seed paired stats (v5.3)
│   ├── multiseed_compute.json        # j82-j87 log-span timing (v5.3)
│   └── runtimes_multiseed.csv        # j82-j87 ledger rows (v5.3)
├── data/                             # historical supporting records (v5.1 snapshot)
├── assets/                           # banner, 3-seed chart, architecture, social card
├── .github/workflows/verify.yml      # CI: manifest check + syntax check
├── CHANGELOG.md                      # v5.3 summary and historical v5.2 diff
├── CITATION.cff                      # GitHub "Cite this repository" metadata
├── LICENSE                           # MIT for code, notebooks, results, records
├── MANIFEST.sha256                   # checksums for every file except itself
└── README.md
```

**Start here**

| Path | What it is |
|---|---|
| `paper/DocGraph_Paper_v5.3.pdf` | Released 58-page manuscript (version 5.3). SHA-256 `170c743967bd266476e58160681c50cb02b088281170d16cca282bba8a9a3f12`. |
| `paper/DocGraph_Paper_v5.2.pdf` | Prior 54-page manuscript (version 5.2, preserved unchanged). SHA-256 `a84bf2420a2c787f429121897c9f0d7f6b6bebd60f5cca18881730ca88d2d340`. |
| `protocol/PRE_REGISTRATION.md` | Frozen pre-registration protocol (dated 2026-12-15). SHA-256 `5265ff793a630b5163a1c05271512a4fdef2347f52b3d095ac43caeb0073a956`, matching Appendix E of the paper. File bytes are unchanged. |
| `code/` | Training and evaluation scripts, shared modules, requirements, run templates and project docs. Start with [`code/README.md`](code/README.md). |
| `notebooks/` | Exact private Kaggle notebooks (and metadata) for the once-only test evaluation (j56) and the seed-0 post-hoc controls (j80, j81). See [`notebooks/README.md`](notebooks/README.md). |
| `results/` | Official TAT-QA dev scores for all 3-seed anchor runs (`j00e/j02/j04`, `j00f/j01/j05`, `j20/j21`, `j22/j23`) and post-hoc controls (`j80`–`j87`), plus 3-seed paired statistics and log-span timing. See [`results/README.md`](results/README.md). |
| `data/` | Supporting research records from 2026-12-25: run ledger (`runtimes.csv`, 54 job rows in the v5.1 snapshot), data-collection report, licences, truncation, preprocessing cost, TAT-DQA summaries, versions, reference check, and the original proposal for the two controls. These files are unedited historical records; see [`data/README.md`](data/README.md). |
| `assets/` | README banner, 3-seed results chart (`assets/results.png`), architecture overview, and a 1280×640 social preview card (`assets/social-preview.png`). |

## Quickstart

Clone and verify the exact package bytes:

```bash
git clone https://github.com/abhisheikadithiya-b/docgraph.git
cd docgraph
sha256sum -c MANIFEST.sha256
```

### Reproducing the post-hoc statistics

The TAT-QA dataset files are not redistributed here; download them with the
script (from the repository root):

```bash
python -m pip install -r code/requirements.txt
python code/scripts/01_download_tatqa.py
```

Then re-score and recompute the paired statistics. If all six models are
supplied, `analyze_posthoc.py` uses the six comparisons stored in
`results/posthoc_paired_stats.json` (the official metric files are fetched once
into `code/scripts/.official/`):

```bash
python code/scripts/analyze_posthoc.py --gold data/tatqa_dataset_dev.json \
    --model j00e=results/anchors/j00e_base_structured_s0/eval_dev.json \
    --model j00f=results/anchors/j00f_dg_structured_s0/eval_dev.json \
    --model j22=results/anchors/j22_base_shuffle_s0/eval_dev.json \
    --model j20=results/anchors/j20_dg_shuffle_s0/eval_dev.json \
    --model j80=results/j80_coord_text_s0/eval_dev.json \
    --model j81=results/j81_capacity_s0/eval_dev.json \
    --out results/posthoc_paired_stats.json
```

Training commands for j80 and j81 (and the anchors) are in
[`code/README.md`](code/README.md) and in the notebooks. The two post-hoc
controls ran on Kaggle Tesla T4 with LoRA rank 16 (`--serialize shuffle_rc`)
and rank 57 (`--serialize structured`) respectively.

## Limitations of this release

- **Not run:** Gate 2 (V1 and V2 were dropped under the protocol's cut order) and intermediate corruption levels (only full shuffling was tested).
- **Registration:** the protocol was not externally registered; timing evidence is local file metadata and a hash.
- **Reproducibility:** model checkpoints and most raw outputs (including the test split) are not included. `canonical_stats.py` and `run_pairs.sh`, cited in the paper, are not available, so not every table can be regenerated.
- **Compute:** 16 of 62 job records have no recorded time.

### Detailed gaps

| Area | Status |
|---|---|
| **Gate 2** (V1 graph-biased attention, V2 cell-level visual cross-attention) | Not implemented and not run. No Gate 2 numbers are reported or implied. |
| **Intermediate corruption levels** | Not run. Only all-or-nothing shuffling was tested; the proposed 25/50/75% row-shuffling experiment remains optional. |
| **Error analysis (100 discordant cases)** | **AI-labelled and AI-reviewed, not human-verified.** Two AI passes over 100 stratified cases (`j20` vs `j80`, seed 0) are reported in v5.3 Appendix I (5 labels changed, 42 reasons updated, 13 unclear/borderline cases flagged). No human review was conducted. |
| **Related-work expansion** | Not done. Section 2 is unchanged from earlier drafts. |
| **Companion PDF** | Not updated. `DocGraph_Research_Companion.pdf` is a stale 15-page document and is not included. |
| **Protocol registration** | Not externally registered. Timing evidence is local file metadata and a hash (Appendix E). The frozen file is public in this repository, but a public archive/DOI deposit would be stronger. |
| **Run-time record** | Partial. 16 of 62 job records have no recorded time (`46` valued = `77.43 h`: `48.64 h` log-derived + `28.79 h` archive-derived); no GPU-busy time and no energy or carbon figure were measured. Recorded hours are session-log spans, not billed GPU hours. |
| **Other unrun items in the paper** | OCR-text and stronger-VLM variants, ConvFinQA, MultiHiertt, 1.5B scale, low-data Phase F/H and the local Phase J 7B probe remain unrun or unreported. The FinQA pilot is single-seed and was a NO-GO. |
| **Checkpoints** | Not included. Adapter weights and Kaggle working directories are not in this repository; the notebooks and code are. |
| **Raw evaluation files** | A selected set. Included are official and raw dev evaluation files for all 3-seed anchors (`j00e/j02/j04`, `j00f/j01/j05`, `j20/j21`, `j22/j23`) and all eight post-hoc runs (`j80`–`j87`), sufficient to reproduce v5.3 Tables 40–42 and paired statistics. Raw outputs for TAT-DQA, the j66–j79 ablations, FinQA, latency benchmarks, and the test split are not included; Appendix B lists their source paths in the author's archive. |
| **Two analysis scripts cited in the paper** | Not available. The original `canonical_stats.py` (Appendix K.3) and `run_pairs.sh` (Appendix B) were not present in the workspace when this release was packaged. For the included files, the paired McNemar tests, question bootstrap and table-clustered bootstrap can be reproduced with `code/scripts/analyze_posthoc.py`; related utilities are `paired_stats.py`, `pooled.py` and `pooled_struct.py`. The full script that regenerated every table in the paper was not recoverable. |
| **Manuscript front matter** | Author, affiliation, contact, target venue and submission ID are left blank (no `"____"` or `"-"` placeholders) on page 1 of v5.3. |
| **Appendix B editorial note** | The TAT-DQA per-seed EM row still says "verify against raw files". The values were verified locally against raw outputs (j36 60.04/66.37, j37 60.22/66.97, j38 58.70/65.59, j39 58.58/65.53); the note remains in the PDF. |
| **Other optional analyses** | Appendix K.4 lists items not computed: ablation breakdowns by scale and table size, full TAT-DQA breakdowns, multiple-comparison corrections, and truncation causality. Some noise/test seed-level intervals in Table 24b are dashes. |
| **Third-party terms** | TAT-QA, SigLIP, Qwen2.5, SmolLM and other third-party datasets/models are not redistributed here and remain subject to their own licences (recorded in `data/licences.csv`). |

## Data and repository notes

- **Historical records in `data/`.** `data/REPORT.md`, `data/proposals.md` and
  `data/runtimes.csv` describe the 2026-12-25 state (54 jobs, 64.95 h, controls
  listed as proposals only). They are kept byte-for-byte for provenance. The
  current v5.3 state is in `paper/DocGraph_Paper_v5.3.pdf`, `results/README.md`,
  `results/multiseed_paired_stats.json`, `results/multiseed_compute.json` and
  `results/runtimes_multiseed.csv` (with v5.2 seed-0 records preserved in
  `results/posthoc_*.json` and `results/runtimes_posthoc.csv`). Do not read the
  old proposal status as an unrun claim.
- **Local paths.** The `data/` files, some code docs (`code/docs/ROADMAP.md`),
  notebook metadata, and the `eval`/`gold` fields inside evaluation JSON files
  contain local paths from the author's machine (for example
  `/home/adithiya/...`, `/tmp/opencode/...`, `/kaggle/working/out/...`,
  `data/tatqa_dataset_dev.json`). They contain no credentials, API keys, or
  tokens, but they are visible in this public repository.
- **Kaggle metadata.** The notebooks reference the private Kaggle dataset
  `adithiyab/docgraph-v2-code` and private kernel IDs. They are included as
  exact run provenance; equivalent code is in `code/`, and the j80/j81
  notebooks show the commands used.
- **Run-time convention.** `runtimes.csv` uses the log span when both log and
  archive intervals exist. For Phase E this gives 18.44 h; archive intervals
  for j38, j39, j39b and j39c would instead give 13.32 h (training and
  evaluation only). The j39b/j39c log spans include parse gaps of about
  2.3–2.4 h each. Archive timestamps may not equal true run start/end. Per-job
  values are rounded to two decimals while phase and grand totals use
  unrounded values.

## Citation

GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff).
The author metadata uses the repository owner name; update it if the
manuscript author list changes when the front matter is filled in.

```bibtex
@misc{adithiya2026docgraph,
  author       = {{Abhisheik Adithiya B}},
  title        = {DocGraph: Simple Row/Column Tags Beat a Graph Encoder on Scrambled TAT-QA Tables --- manuscript v5.3 release},
  year         = {2026},
  howpublished = {\url{https://github.com/abhisheikadithiya-b/docgraph}},
  note         = {Manuscript v5.3; code, notebooks, 3-seed post-hoc results, and frozen protocol}
}
```

## Licence

Copyright © 2026 Abhisheik Adithiya B.

- **Code, notebooks, results, data records, protocol and repository docs:** MIT
  License — see [`LICENSE`](LICENSE).
- **Manuscript PDFs (`paper/DocGraph_Paper_v5.3.pdf`,
  `paper/DocGraph_Paper_v5.2.pdf`) and visual assets (`assets/`):** Creative
  Commons Attribution 4.0 International (CC BY 4.0) — see
  [`paper/LICENSE.md`](paper/LICENSE.md). You may share and adapt them for any
  purpose, including commercial, with appropriate attribution, a link to the
  licence, and an indication of changes.

Third-party datasets and models (for example TAT-QA, SigLIP, Qwen2.5, SmolLM)
are not redistributed here and remain subject to their own licences. Licence
strings, sources and the access date (2026-12-25) are recorded in
`data/licences.csv`; the manuscript's Section 9 Licences paragraph summarises
them. These third-party terms are not overridden by the repository licences.

## Repository, releases and verification

- **Public repository:** <https://github.com/abhisheikadithiya-b/docgraph>
- **Releases:** <https://github.com/abhisheikadithiya-b/docgraph/releases>
  (the `v5.3` release attaches `DocGraph_Paper_v5.3.pdf` and a ZIP of this
  package; `v5.2` remains preserved).
- **CI:** [`.github/workflows/verify.yml`](.github/workflows/verify.yml) checks
  `MANIFEST.sha256` and compiles every Python script on each push to `main`.

```bash
sha256sum -c MANIFEST.sha256
sha256sum protocol/PRE_REGISTRATION.md
# expected: 5265ff793a630b5163a1c05271512a4fdef2347f52b3d095ac43caeb0073a956
sha256sum paper/DocGraph_Paper_v5.3.pdf
# expected: 170c743967bd266476e58160681c50cb02b088281170d16cca282bba8a9a3f12
sha256sum paper/DocGraph_Paper_v5.2.pdf
# expected: a84bf2420a2c787f429121897c9f0d7f6b6bebd60f5cca18881730ca88d2d340
```

The frozen protocol in this package has the SHA-256 cited in Appendix E. A
separate working copy with a later 2026-12-20 status addendum exists in the
author's local project (SHA-256
`79578277da38676abea8baf480cbcd4dc39e9fcf53dfc51d101098e8a36192dd`, 15,532
bytes); it is not the hash cited in the paper and is not included here.
