# domains_dyscalculia — plan

Goal: one repo from which every number, figure and table in the paper (main + supplement) can be reproduced, with each one traceable to exactly one script and one input file.

Draft 2026-11-03. Nothing created or pushed yet.

---

## 1. Architecture

```
toolboxes (external, version-pinned in environment.yml)
  bauer v0.4.0 (tag, commit e406694) · braincoder · GLMsingle · nilearn · neuromaps · infomap · wb_command
        │
separate pipeline repo (pinned by tag)
  pfm_pattern_pipeline  → individual PFM network maps     [sciencecloud]
        │
domains_dyscalculia repo
  pipelines/   cluster/cloud steps that produce derivatives (GPU / long runs)
  analysis/    local steps that read derivatives → every paper number, figure, table
```

Decisions so far:
- **PFM stays a separate repo** (`mrenke/pfm_pattern_pipeline`). It's reusable (ASD, SMILE) and already split out. The repo pins a tag of it and imports from it. Group comparisons on the maps (NPC network areas, DAN patches) live in the paper repo, as the pipeline's own CLAUDE.md already says.
- **No separate nPRF repo.** The paper-relevant scripts from `numrisk/fmri_analysis/encoding_model/` are copied into `pipelines/nprf/`. braincoder is the toolbox.
- **No full copy of `dyscalculic_ddm`.** Only the code behind the fits the paper uses is extracted into `pipelines/behaviour_model/`, with credit to Gilles and a link to the full repo (which has the model sweep and diagnostics).

## 2. Proposed layout

```
domains_dyscalculia/
├── README.md                 what the paper is, how to reproduce, data access
├── RESULTS_MAP.md            every paper number/figure/table → script → input file
├── environment.yml           pinned: bauer @ v0.4.0, braincoder, pfm_pattern_pipeline @ vX
├── config.py                 data/derivative paths, one place
├── pipelines/                runs on cluster/cloud, produces derivatives
│   ├── behaviour_model/
│   │   ├── fit_pmc.py        build + fit the PMC model variants (extracted from dyscalculic_ddm/fit_ddm.py)
│   │   ├── simulate_refit.py Supp Fig 5 parametric bootstrap (from recover_bootstrap.py)
│   │   └── run_fit.sh        SLURM wrapper
│   ├── nprf/
│   │   ├── fit_glm.py        GLMsingle single-trial betas (from glm_denoise/)
│   │   ├── fit_nprf_cv.py
│   │   ├── decode_cv.py      (from decode_select_voxels_cv.py)
│   │   └── submit_*.sh
│   └── pfm/
│       └── README.md         how pfm_pattern_pipeline was run for this dataset (tag, config, commands)
├── analysis/                 runs locally from derivatives
│   ├── 01_behaviour_raw_probit.py     Fig 1B–C, raw stats, probit
│   ├── 02_behaviour_pmc.py            Fig 1E, Supp Table 1, Supp Notes 1–3, Supp Figs 1, 2, 4, 5
│   ├── 03_nprf.py                     Fig 2, Supp Table 2, decoding precision
│   ├── 04_pfm_networks.py             Fig 3, Supp Tables 3–4
│   ├── 05_brain_behaviour.py          Fig 4, Williams tests, Supp Note 4
│   ├── 06_participants.py             Table 1
│   └── 07_power_sensitivity.py        Methods sensitivity analysis
├── results/
│   └── numbers.json          every number quoted in the text, written by the analysis scripts
└── figures/
```

`numbers.json` is the safeguard against the two-fits problem we just found. The text quotes only what is in it, and a small check script compares it against a text export of the manuscript.

## 3. Behavioural model — which fits the paper actually uses

From Gilles's `notes/data/overview.json` and `collect_overview.py` (trace labels on `sciencecluster:/shares/zne.uzh/gdehol/dyscalculic_ddm/`):

| Paper item | Model | Trace label | Group term on |
|---|---|---|---|
| Main PMC-RDM results, Fig 1E, Supp Table 1 | RDM, full drift | `rdm_max_cont_hn` | all 6 (perc., mem., a, t₀, w₀, w_s) |
| Choice-only PMC (Supp Note 3) | choice | `choice_pm_hn` | perc., mem. |
| Supp Fig 4 (RDM vs DDM, LOO Δelpd 738) | RDM + DDM | `rdm_full_cont_hn`, `ddm_full_cont_hn` | 4 params each |
| Supp Fig 5 (choice-only refit simulation) | sim from RDM full drift, refit choice | `recover_boot/` | — |

To decide:
- [ ] Supp Fig 4 currently compares the 4-parameter RDM (`rdm_full`) to the DDM. If the paper reports `rdm_max` everywhere, either refit the DDM with the same 6-parameter group structure or state in the legend that the comparison uses the 4-parameter versions. (`rdm_max` elpd −8770.8 vs `rdm_full` −8769.0, so the Δ to the DDM barely changes: ~736 vs 738.)
- [ ] Check the Supp Fig 5 refit target. `recover_bootstrap.py` refits `choice_group`; the paper's real-data choice-only estimate (−0.19) matches `choice` = `choice_pm_hn`. Confirm with Gilles that these are the same specification.
- [ ] Subject-level parameters used in Fig 4 / Supp Figs 1–2 / Supp Note 1: confirm they come from `rdm_max` (not `rdm_full` or the old `numrisk` bauer models).
- [ ] Ask Gilles to tag the `dyscalculic_ddm` commit the traces came from, so the extracted code can cite it.

Extraction scope for `fit_pmc.py`: the `RaceMagnitudeComparisonRegressionModel` class and the `build_model` path for these 4 specs, the fitting recipe (`rt ≥ 0.20 s`, `p_outlier = 0.05`, `w_d ≡ 1`, `fit_v_scale=False`, HalfNormal group SDs, numpyro 4×(2000 tune + 1000 draws)). Probably about 150 of the 300 lines in `fit_ddm.py`.

## 4. nPRF — status needs checking before extraction

`numrisk/fmri_analysis/encoding_model/OVERVIEW.md` (status 2026-08-04) says:
- the encoding fits (`encoding_model.cv.denoise`) and decoding (`decoded_pdfs_stim1…`) date from Aug/Nov 2024, but the GLM betas they read were **rerun and overwritten on 2025-03-27**. The current fits therefore can't be regenerated from the current betas.
- the checked-in `submit_nprf_cv.sh` / `submit_decode_vselect.sh` point at **stim2**, the paper uses stim1.

To decide:
- [ ] Which derivative do the paper's R² numbers come from? The paper reports surface (fsaverage5) R² and a native-T1 robustness check. Find the notebook that produced Fig 2 / `nPRF_R2_group_summary_stats.csv`.
- [ ] Either rerun steps 2–3 on the current GLM betas (numbers may shift slightly) or recover the 2024 GLM betas. For a reproducible repo, rerunning is the clean option.

## 5. Inventory — where the paper's analyses live now

| Paper item | Current location | Notes |
|---|---|---|
| Behaviour model fits | `ruffgroup/dyscalculic_ddm` + cluster traces | see §3 |
| Old bauer models, probit | `numrisk/numrisk/behavior_magjudge/` (`probit_model1.ipynb`, `utils_02.py`) | README there is out of date ("symbolic" task) |
| nPRF fit / decode | `numrisk/numrisk/fmri_analysis/encoding_model/` | see §4 |
| nPRF group stats, Fig 2 | `parietal_patterns/prep_results/` (sciencecloud) | find exact notebook |
| PFM maps | `pfm_pattern_pipeline` | config `config_dnumrisk.py`, reference `ca19magjudgeDDnr` |
| NPC networks, DAN patches, Fig 3 | `parietal_patterns/nets_PFM/npc_net_ana.ipynb`, `prep_results/paperDD_neuralFig2.ipynb` | |
| Fig 4, Williams tests, LOO, power | `prep_results/paperDD_combFig1.ipynb`, `paperDD_results_robustness.ipynb` | |
| Table 1 | `~/Desktop/DNumRisk/paper/Table1_participant_characteristics.csv` | find script |

## 6. Data sharing (open question)

What can be published decides where "reproduce" starts:
- **Derivatives only** (traces of the 4 fits ≈ 1.2 GB, PFM label maps, nPRF R² maps, subject-level measures) on OSF/Zenodo. `analysis/` then runs end to end for anyone, and `pipelines/` is documented but needs restricted data.
- **Raw BIDS** as well (ethics/consent permitting): full reproduction from scratch.

## 7. Order of work (suggestion)

1. Settle §3 and §4 open points (Gilles; nPRF provenance).
2. Make `pfm_pattern_pipeline` importable (`pyproject.toml`, importable module names next to the numbered scripts) and tag it.
3. Create the paper repo (private), `analysis/` first. Port the `prep_results` notebooks to scripts that write `numbers.json`.
4. Extract `pipelines/behaviour_model/` and `pipelines/nprf/`.
5. Fill `RESULTS_MAP.md`, then check the manuscript against `numbers.json`.

## 8. At acceptance

- [ ] Optionally rename the repo to include author + year (e.g. `domains_dyscalculia_Renkert2027`, cf. `MidnightScanClub/MSC_Gratton2018_Codebase`). GitHub redirects old URLs. Do this **before** the Zenodo release.
- [ ] Trim or move out internal notes (`PLAN.md`, `CLAUDE.md`), add `RESULTS_MAP.md` and a license, switch to public.
- [ ] Connect to Zenodo, make a release, add the code DOI to the README and to the paper's Code availability statement.
- [ ] Update the README citation to the journal version.
