# Changes in DocGraph_Paper_v5.2.pdf (relative to v5.1)

Revised: 2026-12-26. Previous: `DocGraph_Paper_v5.1.pdf` (54 pages, preserved
unchanged). New: `DocGraph_Paper_v5.2.pdf` (54 pages, SHA-256
`a84bf2420a2c787f429121897c9f0d7f6b6bebd60f5cca18881730ca88d2d340`).

Content changed on 15 pages: 1, 3, 4, 22, 34, 36, 37, 38, 39, 40, 41, 43, 45,
46, and 47. Every other page received only the running-header version bump
(`MANUSCRIPT v5.1` to `MANUSCRIPT v5.2`). Page 1 also received the date-line
version bump and PDF metadata was updated.

No pre-registered result, gate outcome, held-out test value, or existing table
value was changed. The revision adds the first real results for two post-hoc
baseline controls (j80 coordinate-text, j81 capacity-matched), marks them
post-hoc/exploratory wherever mentioned, and updates the run ledger, provenance
and reproducibility checklist. Gate 2 and intermediate corruption remain unrun.

## Page 1: title block and abstract

- Date line: `Date: 2026-12-25 (version 5.1)` changed to
  `Date: 2026-12-26 (version 5.2)`.
- Abstract mechanism sentence: `the gain is carried by cell geometry that the
  text-only baseline never receives` shortened to `the gain is carried by cell
  coordinates`, so it no longer pre-judges the new controls.
- Abstract ending replaced. Removed `a text baseline that is given cell
  coordinates has not been tested` and added the post-hoc outcomes: j80 scores
  63.91 EM under shuffled order (+18.65 EM over j22, p = 8.6e-45; +7.37 EM
  above DocGraph j20, p = 2.1e-10); j81 (LoRA rank 57, 31.3M trainable) scores
  71.58 EM on structured input (+1.08 EM over the rank-16 baseline,
  p = 0.2125; only 0.96 EM below DocGraph, p = 0.296). Final sentence: `The
  evidence supports cell geometry, not an advantage of the graph architecture
  over these controls.`

## Page 3: Section 1.1 "What we found"

- Added a final bullet, **Post-hoc baselines**, with the j80 and j81 results
  above; both labelled single-seed and exploratory.
- Because of the added bullet, the `1.2 Contributions` heading and its first
  bullet moved from the bottom of page 3 to the top of page 4.

## Page 4: Sections 1.2 and 1.3

- `1.2 Contributions` heading moved to the top of the page (see page 3); it was
  redrawn in the original dark-teal heading style.
- Third contribution bullet extended: after the two failed gates and post-hoc
  disclosure, it now names the two post-hoc baseline controls added in v5.2 and
  states that the coordinate-tag baseline beats DocGraph under shuffled order
  and the capacity-matched baseline removes most of the clean-input gap.
- Fourth bullet changed `the scrambled-order gain depends entirely on cell
  geometry` to `DocGraph's scrambled-order gain depends entirely on cell
  geometry`.
- `1.3 What we do not claim` rewritten: added `or that DocGraph outperforms
  stronger text-only controls`; removed `In scrambled mode DocGraph receives
  true cell geometry that the text baseline never sees`; now states that the
  post-hoc coordinate-text control (j80) scores 7.37 EM higher than DocGraph
  and a capacity-matched baseline closes most of the clean-input gap
  (Section 11.3).

## Page 22: continuation of Section 6.4 / Table 7d

- Two-line continuation above Table 7d replaced. Removed the old sentence
  `Whether a text model that is simply told each cell's row and column in its
  prompt would close the gap is not tested here...`. New text reports j80:
  `63.91 EM, +18.65 EM over j22 and +7.37 EM above j20.`
- Table 7d and the rest of page 22 are unchanged.

## Page 34: Section 7.2

- Final sentences of the paragraph replaced. Removed `the open question is
  which component is responsible` and the unattributed `the gain survives...`
  wording. New text attributes the ablation result to DocGraph, says its gain
  comes from cell geometry, and adds that a post-hoc coordinate-text baseline
  (j80) beats DocGraph by 7.37 EM (Section 11.3).

## Page 36: end of Section 7.6 and Section 7.7

- Final paragraph replaced. Removed `Two follow-up controls remain open. First,
  a text baseline... would show how much of the gain a graph encoder is
  needed. Second, intermediate corruption levels... would show...`. New text
  reports that j80 scores 63.91 EM, +7.37 EM above DocGraph (j20) under
  shuffled order (Section 11.3), and says intermediate corruption levels remain
  unrun.
- Section 7.7 second bullet replaced: `If order may be corrupted... cell
  geometry is worth far more: DocGraph gains up to 11 EM, and prompt row/column
  tags give a baseline +18.65 EM.`

## Page 37: end of Section 7.11

- Final paragraph rewritten. Removed `The result supports using explicit cell
  positions... It does not show a learned graph mechanism beyond what cell
  coordinates already provide.` New paragraph reports: j80 scores +18.65 EM
  over j22 and +7.37 EM above DocGraph, so the shuffled-order gain does not
  require the graph encoder or vision features; j81 scores +1.08 EM over j00e
  (p = 0.2125) and leaves DocGraph only 0.96 EM ahead (p = 0.296), so most of
  the clean-input gap is explained by capacity. It concludes that the evidence
  supports cell geometry, not an advantage of the graph architecture over
  simpler coordinate tags or a matched-capacity baseline, and notes both
  controls are single-seed and exploratory.

## Page 38: Section 8 "Limitations"

- **Information asymmetry** bullet now says the text baseline sees only cell
  text, `or the row and column tags of the post-hoc j80 control`.
- **The scrambled-order gain is a geometry effect** bullet rewritten: says
  DocGraph's gain disappears without cell coordinates, then reports that in
  j80, telling the text baseline each cell's row and column gives +18.65 EM
  over j22 and +7.37 EM over DocGraph (j20), so the gain does not require the
  graph encoder or vision features; the control is single-seed and
  exploratory.
- **Parameter count** bullet rewritten: removed `No capacity-matched baseline
  was run`; adds j81 (LoRA rank 57, 31.3M trainable) at 71.58 EM, +1.08 EM
  over j00e (p = 0.2125) and only 0.96 EM below DocGraph j00f (p = 0.296), so
  most of the clean-input gap is consistent with capacity; single-seed and
  exploratory.
- Removed the **Unrun baselines** bullet and replaced it with **Post-hoc
  baselines**: j80 and j81 were run after the frozen gates with seed 0 and are
  exploratory; j80 beats DocGraph under shuffled order, j81 closes most of the
  clean-input gap; Gate 2 and intermediate corruption remain unrun.
- Existing limitation bullets on the page are unchanged in substance (some
  lines re-flowed).

## Page 39: Sections 9 and 10

- **Section 9 Compute** updated: `40 of 56 job records totals 68.18 h (39.39 h
  from log timestamps, 28.79 h from archive timestamps); 16 records have no
  time` (was `38 of 54 ... 64.95 h (36.16 h ...)`). The caveat that this is
  session time, not GPU-busy time, and that no energy/carbon figure was
  measured is unchanged.
- **Section 10 Conclusion** rewritten. Removed the old closing `The central
  open question is whether a text baseline that receives cell coordinates in
  its prompt, or a capacity-matched baseline, would match DocGraph...`. The
  conclusion keeps the earlier results (scrambled-order gain, geometry effect,
  small clean-input gain, failed primary gates, FinQA NO-GO, capacity and
  latency caveats) and adds the two post-hoc single-seed controls, which
  `undercut the architectural claim`: j80 63.91 EM under shuffled order
  (+18.65 over j22, +7.37 over j20, p = 2.1e-10); j81 71.58 EM on structured
  input (+1.08 over j00e, p = 0.2125; 0.96 below DocGraph, p = 0.296). Ends
  that the evidence supports the value of cell geometry, not an advantage of
  the graph architecture over a prompt-level coordinate tag or a
  capacity-matched baseline.

## Page 40: Section 11.3 heading and introduction

- Heading changed from `11.3 Proposed follow-up controls (not yet run)` to
  `11.3 Follow-up controls (two post-hoc, one proposed)`.
- Introduction replaced: two of the three controls were run after the frozen
  gates as single-seed post-hoc baselines; the third remains proposed. Both
  weaken the architectural claims (Section 11.3.1) and neither changes the
  frozen gates or gate outcomes.
- Sections 11.1 and 11.2 (Tables 11-13) are unchanged.

## Page 41: Tables 36-37 and new Section 11.3.1

- Table 36 status cells updated: coordinate-text control is `run post-hoc
  (j80, seed 0)` (was `proposed, needs approval`); capacity-matched baseline is
  `run post-hoc (j81, seed 0)` (was `proposed`); intermediate corruption stays
  `proposed, optional`. Columns were shifted slightly to widen the Status
  column.
- Table 36 caption changed to `Follow-up controls. The first two were run
  post-hoc (Table 37); the third remains proposed. Costs are earlier estimates
  from logged runtimes of comparable runs (DocGraph about 2.6 h, baseline about
  1.7 to 1.9 h).`
- Removed the old post-table paragraphs (`The first control matters most...`
  and `Implementation status. Patches and notebooks for the first two controls
  have been prepared but not run...`).
- Added heading `11.3.1 Post-hoc control results` and one-line introduction:
  both controls use seed 0 and the same training settings as their anchors;
  exploratory and no gate outcome changes.
- Added **Table 37**, six rows (j00e, j81, j00f, j22, j80, j20) with trainable
  parameters, condition, EM, F1, Delta EM and p:
  - j00e baseline, structured: 8,798,208; 70.50 / 77.82.
  - j81 capacity-matched baseline, structured: 31,343,616; 71.58 / 78.14;
    +1.08, p = 0.2125.
  - j00f DocGraph, structured: 31,229,569; 72.54 / 79.32; +2.04, p = 0.0188.
  - j22 baseline, shuffled: 8,798,208; 45.26 / 53.16.
  - j80 coordinate-text baseline, shuffled + `[rXcY]`: 8,798,208; 63.91 /
    71.33; +18.65, p = 8.6e-45.
  - j20 DocGraph, shuffled: 31,229,569; 56.53 / 64.23; +11.27, p = 2.5e-21.
- Added a **Paired comparisons** paragraph with table-clustered 95% CIs and
  exact McNemar p-values: j80 vs j22 +18.65 EM (CI [+15.47, +21.88],
  p = 8.6e-45); j80 vs j20 +7.37 EM (CI [+4.68, +10.07], p = 2.1e-10); j81 vs
  j00e +1.08 EM (CI [-0.60, +2.76], p = 0.2125); j00f vs j81 +0.96 EM
  (CI [-0.66, +2.58], p = 0.296).
- Added a **Reading** paragraph: j80 exceeds j22 by 18.65 EM and DocGraph by
  7.37 EM (p = 2.1e-10) with 8.8M trainable parameters against 31.2M, so the
  shuffled-order advantage is a property of cell-position information that can
  be delivered in the prompt, not evidence for the graph encoder or vision
  features. On structured input, rank 57 gives 31,343,616 trainable parameters
  (0.37% above DocGraph) and 71.58 EM: +1.08 over j00e (p = 0.2125), only 0.96
  below DocGraph (p = 0.296), so most of the clean-input gap is explained by
  capacity. Both results are single-seed post-hoc evidence and do not change
  the failed pre-registered gates.

## Page 43: Appendix B "Provenance of Every Number"

- Added two provenance rows:
  - `Post-hoc controls (j80, j81)` -> `results/j80_coord_text_s0,
    j81_capacity_s0 (eval_dev.official.json)`
  - `Post-hoc paired statistics` -> `analyze_posthoc.py output:
    results/posthoc_paired_stats.json`
- Scorer/statistics line now reads: `Statistics: run_pairs.sh, pooled.py,
  pooled_struct.py, analyze_posthoc.py (post-hoc controls).`

## Page 45: Appendix D "Run Ledger and Compute"

- Table D1 gained the row `post-hoc | j80 coordinate-text; j81
  capacity-matched (2 jobs) | done | 3.22`.
- Total row changed from `38 valued job records of 54; 16 UNKNOWN` / `64.95`
  to `40 valued job records of 56; 16 UNKNOWN` / `68.18`.
- Table caption now adds `j80 and j81 from Kaggle log spans.`
- Per-job paragraph adds `j80 1.67, j81 1.55` in the post-hoc list.
- Ledger notes updated: 56 job records, 40 with recorded times (68.18 h): 21
  log-derived (39.39 h) and 19 archive-derived (28.79 h); 16 records have no
  time. Adds that j80 and j81 use the log span of their Kaggle session. The
  Phase E archive-interval caveat (13.32 h vs 18.44 h), the j39b/j39c parse-gap
  caveat, the archive-timestamp caveat, and the rounding note are kept; grand
  total updated to 68.18 h.

## Page 46: Appendix E "Pre-Registration Summary and Deviations"

- Added a final E.2 bullet, **Post-hoc baseline controls**: j80 and j81 were run
  on 26 December 2026 after the frozen gates and read-only test evaluation;
  prompts passed the consistency gate (160/160 and 120/120 table cases); both
  are single-seed exploratory analyses and do not alter any gate outcome
  (Section 11.3). Notes j80 scores 7.37 EM above DocGraph under shuffled order
  and j81 leaves DocGraph 0.96 EM ahead (p = 0.296).
- Table E1 (gates) and the protocol-date evidence paragraph are unchanged in
  substance; the evidence paragraph moved down to make room for the new bullet.

## Page 47: Appendix F "Reproducibility Checklist"

- `Code released`: `not yet` changed to `yes (code, notebooks, evaluation
  files with this release)`.
- `Seeds reported`: added `; 0 (post-hoc)`.
- Added row `Post-hoc controls | j80 coordinate-text; j81 LoRA rank 57; seed 0;
  after gates`.
- `Total compute`: `partial record: 64.95 h over 38 of 54 job records` changed
  to `partial record: 68.18 h over 40 of 56 job records (Appendix D)`.

## Pages 2-54: running headers

- `MANUSCRIPT v5.1` changed to `MANUSCRIPT v5.2` on all 53 pages that carry the
  running header (page 1 uses the title banner).

## PDF metadata

- Subject: `Revised version 5.2 (2026-12-26): post-hoc coordinate-text and
  capacity-matched baseline controls, code release, updated run ledger.`
- Keywords: `DocGraph; TAT-QA; table question answering; pre-registration;
  revision 5.2`.
- Title unchanged.

## Not changed / still open

- All pre-registered outcomes and previously reported values are unchanged:
  Gates 1 and 3 failed, Gate 4 passed with a weak margin, Gate 2 was not run,
  and the once-only held-out test result (+0.84 EM, p = 0.3326) is untouched.
- Gate 2 (V1 graph-biased attention, V2 cell-level visual cross-attention) is
  still not implemented or run.
- Intermediate corruption levels (partial row shuffling) remain unrun and
  proposed only.
- Manual error analysis is still not done (Appendix I; Section 7.5).
- Related Work was not expanded.
- The companion PDF (`DocGraph_Research_Companion.pdf`) was not updated and is
  not included.
- The protocol was not externally registered; Appendix E's local-timestamp and
  hash evidence is unchanged apart from the added post-hoc bullet.
- `data/runtimes.csv` and the other files in `data/` remain the unedited v5.1
  snapshot; j80/j81 rows are in `results/runtimes_posthoc.csv` and the updated
  ledger is in the v5.2 paper.
