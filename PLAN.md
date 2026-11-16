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

- **Paths:** all in `config.py`. The analysis reads everything from one root, `ds-dnumrisk` on the AdaBD share (since 2026-11-13; the needed subset of the cloud volume `/mnt_03` was copied there). On another machine: `export DNUMRISK_ROOT=<AdaBD mount>/Data/SMILE_Data/DNumRisk/ds-dnumrisk`. The pipelines keep their cloud-VM paths.
- **Run order:** `01` → `02` → `supplement/supp_fig4` (behaviour env), `03` → `04` → `supplement/supp_fig3` (neural env), then `05` (behaviour env), `07` (either env). `04 --no-figures`: numbers and tables only.
- **Outputs:** `ds-dnumrisk/paper_materials/domains_dyscalculia_v01/`, one subfolder per result section, `numbers.json` at its root. Each script owns named sections of `numbers.json` and records its script, input file(s) and repo commit. The text quotes only numbers from there.
- **Envs, split by domain** (`envs/*.yml`, exported from the cloud VM, Linux pins):
  - behaviour = `dyscalculic_ddm` (`envs/behaviour.yml`): `pipelines/behaviour_model/`, `analysis/01`, `02`, `05`, `supplement/supp_fig4`
  - neural = `numrefields` (`envs/neural.yml`): `pipelines/nprf/`, `pipelines/pfm/`, `analysis/03`, `04`, `supplement/supp_fig3` (PFM helpers in `analysis/pfm_maps/`)

## 2. Paper items → scripts

| Paper item | Script | Status |
|---|---|---|
| Fig 1B, raw group tests, probit interactions | `analysis/01_behaviour_raw_probit.py` | ✅ |
| Fig 1E, Supp Table 1, Supp Figs 1–2, Supp Note 1 (correlations, t₀/w₀/w_s, choice-only PMC) | `analysis/02_behaviour_pmc.py` | ✅ from `rdm_max_cont_hn` |
| Supp Note 1: missed deadlines (2.2% vs 1.3%, U = 679, p = .04 **one-sided**) | `analysis/01_behaviour_raw_probit.py` | ✅ (first in Gilles's `w0_vs_missing.py`) |
| Supp Fig 4: RDM vs DDM, RT by overall magnitude (PPC) + LOO | `analysis/supplement/supp_fig4_rdm_vs_ddm.py` | ✅ Δelpd 736.3 (se 49.3) for `rdm_max` vs `ddm_full` (text: 738, from `rdm_full`) |
| Supp Fig 5: choice-only refit simulation | `pipelines/behaviour_model/simulate_refit.py` | open: source of the paper's numbers (1,000 datasets, 82% / 99.5%) unknown. Gilles's notes call the existing `recover_boot/` reps obsolete (old recipe) and RDM recovery not yet done |
| Fig 2, Supp Table 2 (nPRF R², fsLR 32k + threshold sensitivity, native-T1w check) | `analysis/03_nprf.py` | ✅ R² mapped T1w → fsLR directly; mean R² U = 707, p = .019 (was .020) |
| Decoding precision (nPRF r) | `analysis/03_nprf.py` | read from `decoding_r.csv` (2024) for now |
| Supp Fig 3: DAN (PFM) and nPRF R² overlay, example subjects, fsLR 32k | `analysis/supplement/supp_fig3_dan_nprf_overlay.py` | ✅ sub-01, 12 (control), 17, 51 (DD); R² > 0.02, sub-12 > 0.05 |
| Fig 3, Supp Tables 3–4 (NPC networks, DAN patches) + Supp Fig other DAN patches | `analysis/04_pfm_networks.py` | ✅ territory matching; parietal-lateral in the main figure, frontal/temporal patches in the supplement |
| Methods: PFM data quality (PFM-NSI: summary NSI, P(usable), decisions, DD vs TD) | `analysis/04_pfm_networks.py` (from `pipelines/pfm/09_qc_nsi.py`) | ✅ median NSI 0.52, none excluded, DD = TD (p = .51) |
| Supp Note: PFM labelling sensitivity (Jaccard) | `pfm_pattern_pipeline/projects/dnumrisk/paperDD_labelling_sensitivity.py` | numbers exist there; decide whether to bring here |
| Fig 4, Williams tests, Supp Note 4 | `analysis/05_brain_behaviour.py` | ✅ from the per-subject files of 02–04 |
| Table 1 (participants) | `analysis/06_participants.py` | ✅ reads BIDS `participants.tsv` + phenotype files |
| Methods: sensitivity / power analysis | `analysis/07_power_sensitivity.py` | ✅ d = 0.72 (worst case 0.76), \|ρ\| = 0.36 |

Fits (`pipelines/behaviour_model/`, not rerun; the traces in use are the originals):

- `fit_bauer.py`: `rdm_max_cont_hn`, `choice_pm_hn`, `ddm_full_cont_hn`, extracted from `ruffgroup/dyscalculic_ddm`.
- `fit_probit.py`: probit model 2, bambi.
- `pipelines/nprf/`: GLMsingle betas, nPRF fit, decoding, surface projection (copied from `numrisk`).
- `pipelines/pfm/`: individual PFM network maps (copied from `pfm_pattern_pipeline`).

## 3. Decisions, open points, originals

Kept internally, outside this repo: `mrenke/parietal_patterns`, `prep_results/paperDD_DECISIONS.md`
(PFM copy notes: `pfm_pattern_pipeline/projects/dnumrisk/README.md`).

## 4. At acceptance

- [ ] Optionally rename the repo to include author + year (e.g. `domains_dyscalculia_Renkert2027`, cf. `MidnightScanClub/MSC_Gratton2018_Codebase`), **before** the Zenodo release. GitHub redirects old URLs.
- [ ] Trim or move out the internal notes (`PLAN.md`, `CLAUDE.md`), add `RESULTS_MAP.md` and a license, make the repo public.
- [ ] Connect to Zenodo, make a release, add the code DOI to the README and to the paper's Code availability statement.
- [ ] Update the README citation to the journal version.
