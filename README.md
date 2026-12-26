# DocGraph: When Reading Order Breaks — manuscript v5.2 release

This repository contains the revised 54-page manuscript
**`paper/DocGraph_Paper_v5.2.pdf`** (version 5.2, dated 2026-12-26), the
training and evaluation code, the exact Kaggle notebooks for the once-only test
run and the two post-hoc controls, the frozen pre-registration protocol,
selected official evaluation files, and the supporting research records. It
supersedes the v5.1 release (v5.1 is preserved separately and is not duplicated
here).

v5.2 adds the first real results for two controls that earlier drafts listed as
proposed: a text baseline given each cell's row and column in its prompt (j80)
and a capacity-matched baseline (j81). Both were run **post-hoc with a single
seed** after the frozen gates and the once-only test evaluation. They are
labelled exploratory throughout and change no gate outcome.

## Contents

| Path | What it is |
|---|---|
| `paper/DocGraph_Paper_v5.2.pdf` | Revised 54-page manuscript (version 5.2). SHA-256 `a84bf2420a2c787f429121897c9f0d7f6b6bebd60f5cca18881730ca88d2d340`. |
| `CHANGELOG.md` | Page-by-page list of what changed in v5.2 relative to v5.1. |
| `protocol/PRE_REGISTRATION.md` | Frozen pre-registration protocol (dated 2026-12-15). SHA-256 `5265ff793a630b5163a1c05271512a4fdef2347f52b3d095ac43caeb0073a956`, matching Appendix E of the paper. File bytes are unchanged. |
| `code/` | Training and evaluation scripts, shared modules, requirements, run templates and project docs. Start with `code/README.md`. |
| `notebooks/` | Exact private Kaggle notebooks (and metadata) for the once-only test evaluation (j56) and the two post-hoc controls (j80, j81). See `notebooks/README.md`. |
| `results/` | Official TAT-QA dev scores for the four anchor runs and the two post-hoc controls, plus paired statistics and log-span timing. See `results/README.md`. |
| `data/` | Supporting research records from 2026-12-25: run ledger (`runtimes.csv`, 54 job rows in the v5.1 snapshot), data-collection report, licences, truncation, preprocessing cost, TAT-DQA summaries, versions, reference check, and the original proposal for the two controls. See `data/README.md`; these files are unedited historical records. |
| `MANIFEST.sha256` | SHA-256 checksums for every file in this package except the manifest itself. |

## Status at a glance (v5.2)

### Pre-registered outcomes (unchanged from v5.1)

- **Primary pre-registered Gates 1 and 3 failed.** Gate 1 (flat input): +0.92 EM
  against +3.00 required. Gate 3 (TAT-DQA): +1.49 EM against +3.00 required.
  The primary pre-registered claim is not supported.
- **Gate 2 was not evaluated.** Its two variants, V1 (graph-biased attention)
  and V2 (cell-level visual cross-attention), were dropped before running under
  the protocol's cut order; no Gate 2 result exists.
- **Gate 4 passed with a weak margin:** fine-tuned DocGraph vs fine-tuned
  patch-VLM (SmolVLM-500M): 72.54 vs 48.38 EM; p50 103.73 vs 116.16 ms. The
  comparison is not like-for-like.
- **Once-only held-out test (j56, n = 1,663):** baseline 67.83 EM / 75.76 F1;
  DocGraph 68.67 EM / 76.59 F1; difference +0.84 EM points, exact McNemar
  p = 0.3326, table-clustered 95% CI [-0.72, +2.41]. There was no rerun or
  tuning on test.
- **Scrambled-order result:** +11.09 EM over the text baseline (2 seeds), and
  DocGraph's gain disappears when cell box coordinates are zeroed.

### New post-hoc baseline controls (single seed, dev, n = 1,668)

Both controls were run on 2026-12-26 after the frozen gates and test
evaluation. Both are exploratory and do not alter any gate outcome. The
official TAT-QA scorer was used for every number; prompt-consistency gates
passed (160/160 table cases for j80, 120/120 for j81).

| Run | System | Trainable params | Condition | EM / F1 | Comparison | Delta EM | McNemar p | Table-clustered 95% CI |
|---|---|---|---|---|---|---|---|---|
| j80 | Coordinate-text baseline (LoRA rank 16) | 8,798,208 | shuffled + `[rXcY]` prompt tags | 63.91 / 71.33 | vs j22 (shuffled baseline) | +18.65 | 8.6e-45 | [+15.47, +21.88] |
| j80 | Coordinate-text baseline (LoRA rank 16) | 8,798,208 | shuffled + `[rXcY]` prompt tags | 63.91 / 71.33 | vs j20 (DocGraph, shuffled) | +7.37 | 2.1e-10 | [+4.68, +10.07] |
| j81 | Capacity-matched baseline (LoRA rank 57) | 31,343,616 | structured | 71.58 / 78.14 | vs j00e (rank-16 baseline, 70.50) | +1.08 | 0.2125 | [-0.60, +2.76] |
| j00f vs j81 | DocGraph (structured, 72.54) vs capacity-matched baseline | 31,229,569 vs 31,343,616 | structured | 72.54 / 79.32 vs 71.58 / 78.14 | DocGraph vs j81 | +0.96 | 0.296 | [-0.66, +2.58] |

Interpretation, as stated in the paper: a prompt-level row/column tag **beats
DocGraph under shuffled order** (+7.37 EM with 8.8M trainable parameters
against 31.2M), so that gain does not require the graph encoder or vision
features. On clean structured input, matching the baseline's adapter capacity
(rank 57, 31,343,616 trainable parameters = 0.37% above DocGraph) raises the
baseline to 71.58 EM and leaves DocGraph only +0.96 EM ahead (not significant),
so most of the clean-input gap is consistent with capacity. The evidence
supports cell geometry, not an advantage of the graph architecture over these
controls.

## What changed in v5.2

Pre-registered results, gate outcomes, test results, and existing tables were
not changed. The changes are concentrated on 15 pages (1, 3, 4, 22, 34, 36,
37, 38, 39, 40, 41, 43, 45, 46, 47), plus the running header on all other
pages and PDF metadata. See `CHANGELOG.md` for the exact page-by-page list.

1. **New results subsection (page 41, Section 11.3.1).** Table 36 now marks
   the coordinate-text and capacity-matched controls as run post-hoc and keeps
   intermediate corruption as proposed. New Table 37 reports j80, j81 and the
   four anchors; paired comparisons and a Reading paragraph report the results
   and their limits.
2. **Abstract, introduction, discussion, limitations, conclusion and appendices
   updated (pages 1, 3, 4, 22, 34, 36, 37, 38, 39, 40, 41, 46).** The earlier
   "not tested / remains open / would show" wording for the two controls is
   replaced with the actual outcomes. Intermediate corruption and Gate 2
   remain explicitly unrun.
3. **Run ledger and compute updated (pages 39, 45, 47).** The ledger now has 56
   job records, 40 with recorded times, totaling 68.18 h (39.39 h log-derived
   + 28.79 h archive-derived; 16 UNKNOWN). The two added log spans are j80
   1.6720 h (1.67 displayed) and j81 1.5510 h (1.55 displayed). `data/runtimes.csv`
   remains the unedited v5.1 snapshot; the two rows are in
   `results/runtimes_posthoc.csv` and `results/posthoc_compute.json`.
4. **Provenance and checklist (pages 43, 47).** Appendix B adds the post-hoc
   result paths and names `analyze_posthoc.py`. Appendix F records code
   released = yes, post-hoc seed 0, the post-hoc controls, and the updated
   compute total.
5. **Version bump.** Date line and metadata describe version 5.2 (2026-12-26),
   and all 53 running headers changed from `MANUSCRIPT v5.1` to
   `MANUSCRIPT v5.2`.

## Reproducing the post-hoc statistics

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

Training commands for j80 and j81 (and the anchors) are in `code/README.md`
and in the notebooks. The two post-hoc controls ran on Kaggle Tesla T4 with
LoRA rank 16 (`--serialize shuffle_rc`) and rank 57 (`--serialize structured`)
respectively.

## Still not done / known gaps

- **Gate 2 (V1 graph-biased attention, V2 cell-level visual cross-attention):
  not implemented and not run.** No Gate 2 numbers are reported or implied.
- **Intermediate corruption levels: not run.** Only the all-or-nothing shuffle
  was tested; the proposed 25/50/75% row-shuffling experiment remains optional.
- **Manual error analysis: not done.** Appendix I reports quantitative
  breakdowns only; no manual categorisation or worked examples were produced.
- **Related-work expansion: not done.** Section 2 is unchanged from earlier
  drafts.
- **Companion PDF: not updated.** `DocGraph_Research_Companion.pdf` is a stale
  15-page document and is not included.
- **Protocol was not externally registered.** Its timing evidence is local file
  metadata and a hash (Appendix E). Uploading the frozen file makes the hash
  public via the repository history, but a public archive/DOI deposit would be
  stronger.
- **Run-time record is partial.** 16 of 56 job records have no recorded time;
  no GPU-busy time and no energy or carbon figure were measured. Recorded hours
  are session-log spans, not billed GPU hours.
- **Other unrun items in the paper:** OCR-text and stronger-VLM variants,
  ConvFinQA, MultiHiertt, 1.5B scale, low-data Phase F/H and the local Phase J
  7B probe remain unrun or unreported. The FinQA pilot is single-seed and was a
  NO-GO.
- **Checkpoints not included.** Adapter weights and Kaggle working directories
  are not in this repository; the notebooks and code are.
- **Raw evaluation files are a selected set.** Included are official and raw
  dev evaluation files for the four TAT-QA anchors (j00e, j00f, j22, j20) and
  the two post-hoc controls (j80, j81), which are sufficient to reproduce the
  v5.2 Table 37 and paired statistics. Raw outputs for TAT-DQA, the j66-j79
  ablations, FinQA, latency benchmarks, and the test split are not included;
  Appendix B of the paper lists their source paths in the author's archive.
- **Two analysis scripts cited in the paper were not available.** The original
  `canonical_stats.py` (Appendix K.3) and `run_pairs.sh` (Appendix B) were not
  present in the workspace when this release was packaged. For the included
  files, the paired McNemar tests, question bootstrap and table-clustered
  bootstrap can be reproduced with `code/scripts/analyze_posthoc.py`; related
  utilities are `paired_stats.py`, `pooled.py` and `pooled_struct.py`. The full
  script that regenerated every table in the paper was not recoverable.
- **Licence file not included.** See the licence note below.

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
  2.3-2.4 h each. Archive timestamps may not equal true run start/end. Per-job
  values are rounded to two decimals while phase and grand totals use
  unrounded values.

## Licence note

No licence file is included for the manuscript, code, or this bundle. Without
a licence, default copyright applies and others do not receive reuse rights;
the author should choose and add a licence (for example MIT for code and
CC BY 4.0 for the paper) if reuse should be permitted. Third-party dataset and
model licence strings are quoted exactly, with sources and access date
(2026-12-25), in `data/licences.csv`; the manuscript's Section 9 Licences
paragraph summarises them.

## Repository

This package is published as a public GitHub repository:
**https://github.com/abhisheikadithiya-b/docgraph**

The `main` branch holds the v5.2 manuscript, code, notebooks, results, data
records, frozen protocol, README, CHANGELOG and manifest. To clone and verify
the package:

```bash
git clone https://github.com/abhisheikadithiya-b/docgraph.git
cd docgraph
sha256sum -c MANIFEST.sha256
```

## Verification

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
