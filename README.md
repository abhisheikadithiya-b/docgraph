<p align="center">
  <img src="assets/banner.png" alt="DocGraph — When Reading Order Breaks (manuscript v5.2, 2026-12-26)" width="100%">
</p>

<p align="center">
  <a href="paper/DocGraph_Paper_v5.2.pdf"><img alt="Manuscript v5.2" src="https://img.shields.io/badge/manuscript-v5.2-0f766e?style=flat-square"></a>
  <a href="https://github.com/abhisheikadithiya-b/docgraph/actions/workflows/verify.yml"><img alt="Verify release" src="https://github.com/abhisheikadithiya-b/docgraph/actions/workflows/verify.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/abhisheikadithiya-b/docgraph/releases/tag/v5.2"><img alt="Release v5.2" src="https://img.shields.io/github/v/release/abhisheikadithiya-b/docgraph?style=flat-square&amp;label=release&amp;color=0f766e"></a>
  <a href="MANIFEST.sha256"><img alt="SHA-256 manifest" src="https://img.shields.io/badge/checksums-SHA--256-334155?style=flat-square"></a>
  <a href="code/requirements.txt"><img alt="Benchmark: TAT-QA" src="https://img.shields.io/badge/benchmark-TAT--QA-334155?style=flat-square"></a>
  <a href="#licence"><img alt="Licence: MIT (code) / CC BY 4.0 (paper)" src="https://img.shields.io/badge/licence-MIT%20%2B%20CC%20BY%204.0-22c55e?style=flat-square"></a>
</p>

<p align="center">
  <strong>Cell geometry helps small language models answer questions over financial tables —<br>
  but the evidence does not show an advantage of the graph architecture over simpler controls.</strong>
</p>

---

## Overview

DocGraph is a research release on table question answering (TAT-QA). It asks
whether giving a small language model the geometry of a table's cells — their
bounding boxes and layout graph — helps it answer questions over financial
tables. The release contains the revised 54-page manuscript
**`paper/DocGraph_Paper_v5.2.pdf`** (version 5.2, dated 2026-12-26), the
training and evaluation code, the exact Kaggle notebooks for the once-only test
run and the two post-hoc controls, the frozen pre-registration protocol,
selected official evaluation files, and the supporting research records.

v5.2 adds the first real results for two controls that earlier drafts listed as
proposed: a text baseline given each cell's row and column in its prompt (j80)
and a capacity-matched baseline (j81).

> [!IMPORTANT]
> **Everything added in v5.2 is post-hoc and exploratory.** j80 and j81 were run
> on 2026-12-26, after the frozen pre-registered gates and the once-only held-out
> test evaluation. Both use seed 0 and change no gate outcome. The
> pre-registered primary claim (Gates 1 and 3) is **not supported**.

> [!NOTE]
> **v5.1 is preserved separately** and is not duplicated in this repository.
> Pre-registered outcomes, test results, and existing table values are unchanged
> in v5.2. See [`CHANGELOG.md`](CHANGELOG.md) for the page-by-page diff.

## Key results

![Key results chart](assets/results.png)

Official TAT-QA dev scores, single seed 0, n = 1,668. All numbers come from the
official TAT-QA scorer. P-values are exact McNemar tests; intervals are
table-clustered 95% bootstrap CIs.

**Structured input (clean row order)**

| Run | System | Trainable params | EM / F1 | Paired comparison |
|---|---|---:|---|---|
| `j00e` | Text baseline (LoRA rank 16) | 8,798,208 | 70.50 / 77.82 | anchor |
| `j81` | Capacity-matched baseline (LoRA rank 57, **post-hoc**) | 31,343,616 | 71.58 / 78.14 | vs `j00e`: +1.08 EM, p = 0.2125, CI [−0.60, +2.76] |
| `j00f` | DocGraph (LoRA rank 16) | 31,229,569 | 72.54 / 79.32 | vs `j00e`: +2.04 EM, p = 0.0188; vs `j81`: +0.96 EM, p = 0.296, CI [−0.66, +2.58] |

**Shuffled input (row order corrupted)**

| Run | System | Trainable params | EM / F1 | Paired comparison |
|---|---|---:|---|---|
| `j22` | Shuffled text baseline (LoRA rank 16) | 8,798,208 | 45.26 / 53.16 | anchor |
| `j20` | DocGraph, shuffled (LoRA rank 16) | 31,229,569 | 56.53 / 64.23 | vs `j22`: +11.27 EM, p = 2.5e-21 |
| `j80` | Coordinate-text baseline, shuffled + `[rXcY]` tags (**post-hoc**) | 8,798,208 | 63.91 / 71.33 | vs `j22`: +18.65 EM, p = 8.6e-45, CI [+15.47, +21.88]; vs `j20`: +7.37 EM, p = 2.1e-10, CI [+4.68, +10.07] |

**Interpretation, as stated in the paper.** A prompt-level row/column tag
**beats DocGraph under shuffled order** (+7.37 EM with 8.8M trainable parameters
against 31.2M), so that gain does not require the graph encoder or vision
features. On clean structured input, matching the baseline's adapter capacity
(rank 57, 31,343,616 trainable parameters = 0.37% above DocGraph) raises the
baseline to 71.58 EM and leaves DocGraph only +0.96 EM ahead (not significant),
so most of the clean-input gap is consistent with capacity. The evidence
supports **cell geometry**, not an advantage of the graph architecture over
these controls.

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

## What changed in v5.2

Pre-registered results, gate outcomes, test results, and existing tables were
**not** changed. Content changed on 15 pages (1, 3, 4, 22, 34, 36, 37, 38, 39,
40, 41, 43, 45, 46, 47), plus the running header on the remaining pages and PDF
metadata. See [`CHANGELOG.md`](CHANGELOG.md) for the exact page-by-page list.

1. **New results subsection (page 41, Section 11.3.1).** Table 36 marks the
   coordinate-text and capacity-matched controls as run post-hoc and keeps
   intermediate corruption as proposed. New Table 37 reports j80, j81 and the
   four anchors, with paired comparisons and a Reading paragraph.
2. **Abstract, introduction, discussion, limitations, conclusion and appendices
   updated (pages 1, 3, 4, 22, 34, 36, 37, 38, 39, 40, 41, 46).** Earlier
   "not tested / remains open / would show" wording for the two controls is
   replaced with the actual outcomes. Intermediate corruption and Gate 2 remain
   explicitly unrun.
3. **Run ledger and compute updated (pages 39, 45, 47).** 56 job records, 40 with
   recorded times, totaling 68.18 h (39.39 h log-derived + 28.79 h
   archive-derived; 16 UNKNOWN). Added spans: j80 1.6720 h and j81 1.5510 h.
   `data/runtimes.csv` remains the unedited v5.1 snapshot; the two new rows are
   in `results/runtimes_posthoc.csv` and `results/posthoc_compute.json`.
4. **Provenance and checklist (pages 43, 47).** Appendix B adds the post-hoc
   result paths and names `analyze_posthoc.py`. Appendix F records code
   released = yes, post-hoc seed 0, the post-hoc controls, and the updated
   compute total.
5. **Version bump.** Date line and metadata describe version 5.2 (2026-12-26);
   all 53 running headers changed from `MANUSCRIPT v5.1` to `MANUSCRIPT v5.2`.

## Repository map

```text
.
├── paper/
│   ├── DocGraph_Paper_v5.2.pdf       # 54-page manuscript (v5.2), CC BY 4.0
│   └── LICENSE.md                    # CC BY 4.0 scope for paper + visual assets
├── protocol/PRE_REGISTRATION.md      # frozen pre-registration protocol
├── code/                             # training + evaluation scripts and docs
│   ├── scripts/                      # pipeline, model, eval, post-hoc stats
│   ├── docs/                         # run templates, job ledger, roadmap notes
│   └── requirements.txt
├── notebooks/                        # exact Kaggle notebooks: j56, j80, j81
├── results/                          # official/raw dev evals + paired stats
│   ├── anchors/                      # j00e, j00f, j22, j20
│   ├── j80_coord_text_s0/            # post-hoc coordinate-text baseline
│   ├── j81_capacity_s0/              # post-hoc capacity-matched baseline
│   ├── posthoc_paired_stats.json
│   ├── posthoc_compute.json
│   └── runtimes_posthoc.csv
├── data/                             # historical supporting records (v5.1 snapshot)
├── assets/                           # banner, chart, architecture, social card
├── .github/workflows/verify.yml      # CI: manifest check + syntax check
├── CHANGELOG.md                      # page-by-page v5.2 changes
├── CITATION.cff                      # GitHub "Cite this repository" metadata
├── LICENSE                           # MIT for code, notebooks, results, records
├── MANIFEST.sha256                   # checksums for every file except itself
└── README.md
```

**Start here**

| Path | What it is |
|---|---|
| `paper/DocGraph_Paper_v5.2.pdf` | Revised 54-page manuscript (version 5.2). SHA-256 `a84bf2420a2c787f429121897c9f0d7f6b6bebd60f5cca18881730ca88d2d340`. |
| `protocol/PRE_REGISTRATION.md` | Frozen pre-registration protocol (dated 2026-12-15). SHA-256 `5265ff793a630b5163a1c05271512a4fdef2347f52b3d095ac43caeb0073a956`, matching Appendix E of the paper. File bytes are unchanged. |
| `code/` | Training and evaluation scripts, shared modules, requirements, run templates and project docs. Start with [`code/README.md`](code/README.md). |
| `notebooks/` | Exact private Kaggle notebooks (and metadata) for the once-only test evaluation (j56) and the two post-hoc controls (j80, j81). See [`notebooks/README.md`](notebooks/README.md). |
| `results/` | Official TAT-QA dev scores for the four anchor runs and the two post-hoc controls, plus paired statistics and log-span timing. See [`results/README.md`](results/README.md). |
| `data/` | Supporting research records from 2026-12-25: run ledger (`runtimes.csv`, 54 job rows in the v5.1 snapshot), data-collection report, licences, truncation, preprocessing cost, TAT-DQA summaries, versions, reference check, and the original proposal for the two controls. These files are unedited historical records; see [`data/README.md`](data/README.md). |
| `assets/` | README banner, results chart, architecture overview, and a 1280×640 social preview card (`assets/social-preview.png`) for GitHub's Settings → Social preview. |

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
- **Compute:** 16 of 56 job records have no recorded time.

### Detailed gaps

| Area | Status |
|---|---|
| **Gate 2** (V1 graph-biased attention, V2 cell-level visual cross-attention) | Not implemented and not run. No Gate 2 numbers are reported or implied. |
| **Intermediate corruption levels** | Not run. Only all-or-nothing shuffling was tested; the proposed 25/50/75% row-shuffling experiment remains optional. |
| **Manual error analysis** | Not done. Appendix I reports quantitative breakdowns only; no manual categorisation or worked examples were produced. |
| **Related-work expansion** | Not done. Section 2 is unchanged from earlier drafts. |
| **Companion PDF** | Not updated. `DocGraph_Research_Companion.pdf` is a stale 15-page document and is not included. |
| **Protocol registration** | Not externally registered. Timing evidence is local file metadata and a hash (Appendix E). The frozen file is public in this repository, but a public archive/DOI deposit would be stronger. |
| **Run-time record** | Partial. 16 of 56 job records have no recorded time; no GPU-busy time and no energy or carbon figure were measured. Recorded hours are session-log spans, not billed GPU hours. |
| **Other unrun items in the paper** | OCR-text and stronger-VLM variants, ConvFinQA, MultiHiertt, 1.5B scale, low-data Phase F/H and the local Phase J 7B probe remain unrun or unreported. The FinQA pilot is single-seed and was a NO-GO. |
| **Checkpoints** | Not included. Adapter weights and Kaggle working directories are not in this repository; the notebooks and code are. |
| **Raw evaluation files** | A selected set. Included are official and raw dev evaluation files for the four TAT-QA anchors (j00e, j00f, j22, j20) and the two post-hoc controls (j80, j81), sufficient to reproduce the v5.2 Table 37 and paired statistics. Raw outputs for TAT-DQA, the j66–j79 ablations, FinQA, latency benchmarks, and the test split are not included; Appendix B lists their source paths in the author's archive. |
| **Two analysis scripts cited in the paper** | Not available. The original `canonical_stats.py` (Appendix K.3) and `run_pairs.sh` (Appendix B) were not present in the workspace when this release was packaged. For the included files, the paired McNemar tests, question bootstrap and table-clustered bootstrap can be reproduced with `code/scripts/analyze_posthoc.py`; related utilities are `paired_stats.py`, `pooled.py` and `pooled_struct.py`. The full script that regenerated every table in the paper was not recoverable. |
| **Manuscript front matter** | Author, affiliation, contact, target venue and submission ID are blank (`-`) on page 1 of the PDF. |
| **Appendix B editorial note** | The TAT-DQA per-seed EM row still says "verify against raw files". The values were verified locally against raw outputs (j36 60.04/66.37, j37 60.22/66.97, j38 58.70/65.59, j39 58.58/65.53); the note remains in the PDF. |
| **Other optional analyses** | Appendix K.4 lists items not computed: ablation breakdowns by scale and table size, full TAT-DQA breakdowns, multiple-comparison corrections, and truncation causality. Some noise/test seed-level intervals in Table 24b are dashes. |
| **Third-party terms** | TAT-QA, SigLIP, Qwen2.5, SmolLM and other third-party datasets/models are not redistributed here and remain subject to their own licences (recorded in `data/licences.csv`). |

## Data and repository notes

- **Historical records in `data/`.** `data/REPORT.md`, `data/proposals.md` and
  `data/runtimes.csv` describe the 2026-12-25 state (54 jobs, 64.95 h, controls
  listed as proposals only). They are kept byte-for-byte for provenance. The
  current v5.2 state is in the manuscript, `results/README.md`,
  `results/posthoc_paired_stats.json`, `results/posthoc_compute.json` and
  `results/runtimes_posthoc.csv`. Do not read the old proposal status as an
  unrun claim.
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
  title        = {DocGraph: When Reading Order Breaks --- manuscript v5.2 release},
  year         = {2026},
  howpublished = {\url{https://github.com/abhisheikadithiya-b/docgraph}},
  note         = {Manuscript v5.2; code, notebooks, results, and frozen protocol}
}
```

## Licence

Copyright © 2026 Abhisheik Adithiya B.

- **Code, notebooks, results, data records, protocol and repository docs:** MIT
  License — see [`LICENSE`](LICENSE).
- **Manuscript PDF (`paper/DocGraph_Paper_v5.2.pdf`) and visual assets
  (`assets/`):** Creative Commons Attribution 4.0 International (CC BY 4.0) —
  see [`paper/LICENSE.md`](paper/LICENSE.md). You may share and adapt them for
  any purpose, including commercial, with appropriate attribution, a link to
  the licence, and an indication of changes.

Third-party datasets and models (for example TAT-QA, SigLIP, Qwen2.5, SmolLM)
are not redistributed here and remain subject to their own licences. Licence
strings, sources and the access date (2026-12-25) are recorded in
`data/licences.csv`; the manuscript's Section 9 Licences paragraph summarises
them. These third-party terms are not overridden by the repository licences.

## Repository, releases and verification

- **Public repository:** <https://github.com/abhisheikadithiya-b/docgraph>
- **Releases:** <https://github.com/abhisheikadithiya-b/docgraph/releases>
  (the `v5.2` release attaches the manuscript PDF and a ZIP of this package).
- **CI:** [`.github/workflows/verify.yml`](.github/workflows/verify.yml) checks
  `MANIFEST.sha256` and compiles every Python script on each push to `main`.

```bash
sha256sum -c MANIFEST.sha256
sha256sum protocol/PRE_REGISTRATION.md
# expected: 5265ff793a630b5163a1c05271512a4fdef2347f52b3d095ac43caeb0073a956
sha256sum paper/DocGraph_Paper_v5.2.pdf
# expected: a84bf2420a2c787f429121897c9f0d7f6b6bebd60f5cca18881730ca88d2d340
```

The frozen protocol in this package has the SHA-256 cited in Appendix E. A
separate working copy with a later 2026-12-20 status addendum exists in the
author's local project (SHA-256
`79578277da38676abea8baf480cbcd4dc39e9fcf53dfc51d101098e8a36192dd`, 15,532
bytes); it is not the hash cited in the paper and is not included here.
