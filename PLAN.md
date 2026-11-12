# domains_dyscalculia — plan and status

Goal: every number, figure and table of the DD paper (main + supplement) reproducible from this repo, each traceable to one script and one input file. Details of finished work live in the script docstrings and the git history; this file is the overview.

## 1. Setup

```
toolboxes      bauer v0.4.0 (tag, commit e406694) · bambi · braincoder · nilearn · neuromaps · wb_command
pipelines/pfm/  frozen copy of the PFM pipeline (pfm_pattern_pipeline @ 9cec5ed) that made the paper's maps
this repo
  pipelines/   steps that produce derivatives (fits; cluster/cloud, long runs)
  analysis/    reads derivatives → figures, tables, numbers.json
```

- **Paths:** all in `config.py`.
- **Outputs:** `ds-dnumrisk/paper_materials/domains_dyscalculia_v01/`, one subfolder per result section, `numbers.json` at its root. Each script owns named sections of `numbers.json` and records its script, input file(s) and repo commit. The text quotes only numbers from there.
- **Envs, split by domain:**
  - behaviour = `dyscalculic_ddm`: `pipelines/behaviour_model/`, `analysis/01`, `02`, `05`
  - neural = `numrefields`: `pipelines/nprf/`, `analysis/03`, `04`; has `pfm_pattern_pipeline` installed (editable)

## 2. Paper items → scripts

| Paper item | Script | Status |
|---|---|---|
| Fig 1B, raw group tests, probit interactions | `analysis/01_behaviour_raw_probit.py` | ✅ |
| Fig 1E, Supp Table 1, Supp Figs 1–2, Supp Note 1 (correlations, t₀/w₀/w_s, choice-only PMC) | `analysis/02_behaviour_pmc.py` | ✅ from `rdm_max_cont_hn` |
| Supp Note 1: missed deadlines (2.2% vs 1.3%, U = 679, p = .04 **one-sided**) | `analysis/01_behaviour_raw_probit.py` | ✅ (first in Gilles's `w0_vs_missing.py`) |
| Supp Fig 4: RDM vs DDM, RT by overall magnitude (PPC) + LOO | `analysis/supplement/supp_fig4_rdm_vs_ddm.py` | ✅ Δelpd 736.3 (se 49.3) for `rdm_max` vs `ddm_full` (text: 738, from `rdm_full`) |
| Supp Fig 5: choice-only refit simulation | `pipelines/behaviour_model/simulate_refit.py` | open: source of the paper's numbers (1,000 datasets, 82% / 99.5%) unknown. Gilles's notes call the existing `recover_boot/` reps obsolete (old recipe) and RDM recovery not yet done |
| Fig 2, Supp Table 2 (nPRF R², fsLR 32k + robustness checks) | `analysis/03_nprf.py` | **next**, from `paperDD_neuralFig1_v2` |
| Decoding precision (nPRF r) | `analysis/03_nprf.py` | open: `decoding_r.csv` (2024) has no writer; find the code |
| Fig 3, Supp Tables 3–4 (NPC networks, DAN patches) | `analysis/04_pfm_networks.py` | open, from `paperDD_neuralFig2`, territory matching |
| Supp Note: PFM labelling sensitivity (Jaccard) | `pfm_pattern_pipeline/projects/dnumrisk/paperDD_labelling_sensitivity.py` | numbers exist there; decide whether to bring here |
| Fig 4, Williams tests, Supp Note 4 | `analysis/05_brain_behaviour.py` | interim: `analysis/notebooks/fig4_behaviour_neural.ipynb` (neural inputs still old CSVs) |
| Table 1 (participants) | `analysis/06_participants.py` | open: find the script |
| Methods: sensitivity / power analysis | `analysis/07_power_sensitivity.py` | open, from `paperDD_results_robustness.ipynb` |

Fits (`pipelines/behaviour_model/`, not rerun; the traces in use are the originals):

- `fit_bauer.py`: `rdm_max_cont_hn`, `choice_pm_hn`, `ddm_full_cont_hn`, extracted from `ruffgroup/dyscalculic_ddm`.
- `fit_probit.py`: probit model 2, bambi.
- `pipelines/nprf/` (GLMsingle betas, nPRF fit, decoding) is still to be copied from `numrisk/fmri_analysis/encoding_model/`, as documentation of the code that was run.

## 3. Decisions

- **2026-11-03 Repos.** PFM stays a separate repo (pinned tag). nPRF code is copied into `pipelines/nprf/` (no separate repo). From `dyscalculic_ddm`, only the fits the paper uses are extracted, crediting Gilles.
- **2026-11-10 Notebooks.** Only the final notebooks (behavFig1, neuralFig1_v2, neuralFig2, combFig1) are ported. Originals stay in `parietal_patterns` as history. Helpers come from `pfm_pattern_pipeline.analysis`, `plotting.py` is copied here, and nothing comes from numrisk's `measures_registry`. Fig 4 reads the per-subject files written by the earlier scripts, never old `phenotype/` CSVs.
- **2026-11-10 PFM labelling.** Main text: plurality labelling (ref `ca19magjudgeDDnr`) with territory DAN patch assignment; L frontal-lateral finding removed. Supplement: Jaccard one-to-one and per community.
- **2026-11-11 Behavioural fit.** All PMC-RDM numbers come from `rdm_max_cont_hn`. `rdm_full_cont_hn` is dropped; Supp Fig 4 compares `rdm_max` with `ddm_full` (legend: the DDM has a group term on 4 parameters and no w₀/w_s). Fig 1E shows perceptual noise, memory noise and a; w₀ is reported only in Supp Note 1.
- **2026-11-11 nPRF.** Keep the 2024 fits and decoding as derivatives, no rerun (the GLM procedure changed little).
- **2026-11-11 Envs.** One env per domain (behaviour / neural), shared by pipeline and analysis scripts.
- **2026-11-12 PFM pipeline copied.** `pfm_pattern_pipeline` is still under construction and may stay private, so the version that produced the paper's maps (@ `9cec5ed`, 2026-05-30) is copied unchanged into `pipelines/pfm/` (why this commit, what is left out: `pfm_pattern_pipeline/projects/dnumrisk/README.md`). Proposed: copy the downstream helpers used by Fig 3 into `analysis/` as well, so the repo doesn't depend on `pfm_pattern_pipeline` (pending decision).

## 4. Open points

- [ ] **Gilles** (not covered by his notes, checked 2026-11-12): (a) which run produced Supp Fig 5 (1,000 datasets, 82% / 99.5%), with which recipe, and is its refit target `choice_group` the same specification as `choice_pm_hn`? His `CONCLUSIONS.md` calls the old `recover_boot/` reps obsolete. (b) Tag the `dyscalculic_ddm` commit the traces came from.
- [ ] **Text updates from `rdm_max`:** perceptual ~ memory noise ρ 0.43 → 0.48; new w₀ ~ RT ρ = −0.67; w_s p_bayes 0.094 (text says 0.095); w₀ p_bayes is exactly 0.0085, so the text's 0.009 needs half-up rounding.
- [ ] **Subject sets:** nPRF n = 65 (sub-03 excluded), PFM n = 66 (the comment about excluding sub-05 doesn't match the code). Write the rule in one place in `config.py`.
- [ ] **`envs/behaviour.yml`, `envs/neural.yml`:** export from the two conda envs, pinning `pfm_pattern_pipeline @ v0.1.0` (after pushing its tag).
- [ ] **Methods drafts:** keep them in `manuscript/` here, or only in the Google Doc? PFM draft: `pfm_pattern_pipeline/projects/dnumrisk/PFM_methods_dnumrisk.md`.
- [ ] **`parietal_patterns` history:** commit `paperDD_neuralFig1_v2.ipynb` and the `plotting.py` changes so the originals are in git.
- [ ] **Fig 4 notebook:** under `nbconvert` the kernel hung at 100% CPU (cause unknown); its cells run fine as plain Python. Moot once it becomes `05_brain_behaviour.py`.
- [ ] **Final check:** compare `numbers.json` against a text export of the manuscript, then write `RESULTS_MAP.md`.

## 5. Where the originals live (for the parts not yet ported)

Gilles's cluster files (readable with the `sciencecluster` SSH entry):

- **All traces:** `/shares/zne.uzh/gdehol/dyscalculic_ddm/model-<label>_trace.nc`, including `ddm_full_cont_hn` (393 MB).
- **His home directory, tidied on 2026-11-03:** the ad-hoc scripts are in `/shares/zne.uzh/gdehol/home_tidy_20261103/moved/` (`w0_vs_missing.py`, `loo_compare.py`, `subject_hdi*.py`, …).
- **The `recover_boot/` simulation runs:** in his `~/git/dyscalculic_ddm/results/`, which isn't readable for us.

| Paper item | Original |
|---|---|
| Fig 2 (nPRF) | `parietal_patterns/prep_results/paperDD_neuralFig1_v2.ipynb` (VM; untracked there) |
| nPRF fit / decoding | `numrisk/numrisk/fmri_analysis/encoding_model/` (its `OVERVIEW.md`; the checked-in submit scripts point at stim2, the paper uses stim1) |
| Fig 3 (PFM) | `parietal_patterns/prep_results/paperDD_neuralFig2.ipynb` (nearest-centroid → switch to territory) |
| Fig 4 robustness, power | `parietal_patterns/prep_results/paperDD_results_robustness.ipynb` |
| Table 1 | `~/Desktop/DNumRisk/paper/Table1_participant_characteristics.csv` (Mac), script unknown |
| Supp Fig 5 simulation | `dyscalculic_ddm/recover_bootstrap.py`, `aggregate_recovery.py` |

## 6. Data sharing (open)

What can be published decides where "reproduce" starts:

- **Derivatives only** (fit traces, PFM label maps, nPRF R² maps, subject-level measures) on OSF/Zenodo. `analysis/` then runs end to end for anyone; `pipelines/` is documented but needs the restricted data.
- **Raw BIDS as well** (ethics/consent permitting): full reproduction from scratch.

## 7. At acceptance

- [ ] Optionally rename the repo to include author + year (e.g. `domains_dyscalculia_Renkert2027`, cf. `MidnightScanClub/MSC_Gratton2018_Codebase`), **before** the Zenodo release. GitHub redirects old URLs.
- [ ] Trim or move out the internal notes (`PLAN.md`, `CLAUDE.md`), add `RESULTS_MAP.md` and a license, make the repo public.
- [ ] Connect to Zenodo, make a release, add the code DOI to the README and to the paper's Code availability statement.
- [ ] Update the README citation to the journal version.
