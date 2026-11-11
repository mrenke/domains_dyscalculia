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
│   │   ├── fit_probit.py     ✅ probit model 2 (bambi 0.9.2 / PyMC 4.3.0), from numrisk probit_model1.ipynb
│   │   │                     → probit_model-2_trace.netcdf (paper trace: 2024-05-16, no seed; not refit yet)
│   │   ├── fit_bauer.py      ✅ the 3 bauer fits the paper uses (rdm_max, choice_pm, ddm_full), extracted
│   │   │                     from dyscalculic_ddm/fit_ddm.py + production flags; builds checked against the traces
│   │   ├── simulate_refit.py Supp Fig 5 parametric bootstrap (from recover_bootstrap.py)
│   │   └── run_fit.sh        SLURM wrapper
│   ├── nprf/
│   │   ├── fit_glm.py        GLMsingle single-trial betas (from glm_denoise/)
│   │   ├── fić_nprf_cv.py
│   │   ├── decode_cv.py      (from decode_select_voxels_cv.py)
│   │   └── submit_*.sh
│   └── pfm/
│       └── README.md         how pfm_pattern_pipeline was run for this dataset (tag, config, commands)
├── analysis/                 runs locally from derivatives
│   ├── 01_behaviour_raw_probit.py     ✅ Fig 1B, raw group tests, probit interactions, subject-level raw + probit
│   ├── 02_behaviour_pmc.py            ✅ Fig 1E, Supp Table 1, Supp Figs 1–2, Supp Note 1 numbers (Supp Figs 4–5 still open)
│   ├── behaviour_data.py, correlations.py, paper_numbers.py, plotting.py   shared helpers
│   ├── notebooks/                     copied figure notebooks, until converted to scripts
│   ├── 03_nprf.py                     Fig 2, Supp Table 2, decoding precision
│   ├── 04_pfm_networks.py             Fig 3, Supp Tables 3–4
│   ├── 05_brain_behaviour.py          Fig 4, Williams tests, Supp Note 4
│   ├── 06_participants.py             Table 1
│   └── 07_power_sensitivity.py        Methods sensitivity analysis
```

Outputs (figures, tables, `numbers.json`) don't live in the repo: they go to `config.OUTPUT_DIR` = `ds-dnumrisk/paper_materials/domains_dyscalculia_v01/`, one subfolder per result section (`behaviour/`, `brain_behaviour/`, …). Each script owns named sections of `numbers.json`, each recording its script and input file(s).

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
- [x] Decided 2026-11-11: `rdm_full_cont_hn` is dropped from the paper; Supp Fig 4 compares `rdm_max` to `ddm_full_cont_hn` (legend: DDM group term on 4 parameters, it has no w₀/w_s). Was: Supp Fig 4 compares the 4-parameter RDM (`rdm_full`) to the DDM. If the paper reports `rdm_max` everywhere, either refit the DDM with the same 6-parameter group structure or state in the legend that the comparison uses the 4-parameter versions. (`rdm_max` elpd −8770.8 vs `rdm_full` −8769.0, so the Δ to the DDM barely changes: ~736 vs 738.)
- [ ] Check the Supp Fig 5 refit target. `recover_bootstrap.py` refits `choice_group`; the paper's real-data choice-only estimate (−0.19) matches `choice` = `choice_pm_hn`. Confirm with Gilles that these are the same specification.
- [ ] **Switch to `rdm_max_cont_hn` everywhere (open task).** Checked 2026-11-10: subject-level parameters (Fig 4, behaviour matrices) currently come from `rdm_full_cont_hn` (`phenotype/magjudge_bauerV4-rdm_full_cont_hn_sds.csv`, written by `numrisk/behavior_magjudge/magjudge_bauerV4_subwise_params.ipynb` with `model_label` set by hand), and Fig 1D + matrix `w_0` read `model-rdm_full_cont_hn_trace.nc`. Steps:
  1. ✅ 2026-11-11 `analysis/02_behaviour_pmc.py` (trace copied to `ds-dnumrisk/derivatives/cogmodels_magjudge/`). Writes Supp Table 1, Fig 1E, `pmc_rdm_subject_params.csv` (columns `<param>_<scale>`, posterior mean of transformed draws, own-group level) and the `behaviour_pmc` section of `numbers.json`. Reproduces w₀ 0.312 [0.266, 0.361] vs 0.398 [0.345, 0.458], diff 0.086 [0.016, 0.159]; p_bayes is exactly 0.0085 (34/4000 draws), so rounding decides 0.008 vs 0.009. Original plan: small script (in `analysis/02_behaviour_pmc.py` or a helper) that takes the trace path as an argument and writes the subject-level parameters, all on one documented scale (today the CSV softplus-transforms the noise SDs but leaves `a`, `t0` raw, and `w_0` isn't exported). Replaces the hand-set notebook and the `measures_registry` lookup.
     Extended the same day: also the choice-only PMC group table (`choice_pm_hn`, reproduces Supp Note 1), subject-level raw / probit / choice-only measures (`task_subject_measures.csv`; probit computed from `probit_model-2_trace.netcdf`, matches the old CSV), Supp Fig 1 (task-measure matrix) and Supp Fig 2 (cognitive × PMC-RDM). numbers.json sections: `pmc_rdm_group`, `pmc_choice_group`, `supp_fig1_task_correlations`, `supp_fig2_cognitive_correlations`. Validation: with the old `rdm_full` inputs the matrix code reproduces every correlation in the submitted Supp Note 1 (p(FDR) for perceptual ~ a: 0.081 vs 0.082 in the text).
  2. ✅ Fig 1E and Supp Figs 1–2 regenerated from `rdm_max`. Fig 4 notebook switched to the new CSV (`analysis/notebooks/fig4_behaviour_neural.ipynb`) but its neural inputs are still interim, so not run into the output folder yet.
  3. Write the numbers to the numbers file. Supp Table 1 group-level values are already computed. Correlations should shift only slightly (subject-level estimates of the two fits are nearly identical) but must be updated in the paper too, e.g. perceptual noise ~ nPRF R² (ρ = −0.42).
- [ ] Ask Gilles to tag the `dyscalculic_ddm` commit the traces came from, so the extracted code can cite it.

Extraction scope for `fit_bauer.py`: the `RaceMagnitudeComparisonRegressionModel` class and the `build_model` path for these 4 specs, the fitting recipe (`rt ≥ 0.20 s`, `p_outlier = 0.05`, `w_d ≡ 1`, `fit_v_scale=False`, HalfNormal group SDs, numpyro 4×(2000 tune + 1000 draws)). Probably about 150 of the 300 lines in `fit_ddm.py`.

## 4. nPRF — status needs checking before extraction

`numrisk/fmri_analysis/encoding_model/OVERVIEW.md` (status 2026-08-04) says:
- the encoding fits (`encoding_model.cv.denoise`) and decoding (`decoded_pdfs_stim1…`) date from Aug/Nov 2024, but the GLM betas they read were **rerun and overwritten on 2025-03-27**. The current fits therefore can't be regenerated from the current betas.
- the checked-in `submit_nprf_cv.sh` / `submit_decode_vselect.sh` point at **stim2**, the paper uses stim1.

To decide:
- [ ] Which derivative do the paper's R² numbers come from? The paper reports surface (fsaverage5) R² and a native-T1 robustness check. Find the notebook that produced Fig 2 / `nPRF_R2_group_summary_stats.csv`.
- [ ] Either rerun steps 2–3 on the current GLM betas (numbers may shift slightly) or recover the 2024 GLM betas. For a reproducible repo, rerunning is the clean option.

## 5a. Figure notebooks from `parietal_patterns/prep_results/` (decided 2026-11-10)

Final notebooks only: `paperDD_behavFig1`, `paperDD_neuralFig1_v2` (not v1), `paperDD_neuralFig2`, `paperDD_combFig1`, plus `plotting.py`. Copied here and named by paper item; originals stay in `parietal_patterns` as history. Converting to scripts that write the numbers file comes later.

Decisions:
1. **Helpers:** stats (`between_group_comparison`, `compact_summary_table`, `sig_stars`), NPC mask, surfaces and DAN patches come from a tagged `pfm_pattern_pipeline.analysis` (it has the territory matching). `plotting.py` is copied here. `parietal_patterns.utils` and `pfm/utils_01.py` are not imported.
2. **numrisk:** no dependency on `measures_registry`. Bring in only what's needed (`behavior_magjudge.utils.get_data`, a small loader for the cognitive measures) with paths from `config.py`.
3. **Per-subject files:** each figure script writes its per-subject measures; Fig 4 reads those, never old `phenotype/` CSVs. This removes these unclear inputs: `nPRF_r2area.csv` (writer not found, probably fsaverage5), `netsPFM_indArea_NPC.csv` (2026-05-20, older than the `ca19magjudgeDDnr` files, writer commented out), `netsPFM_DANpatches_refAtlas-ca19magjudgeDDnr.csv` (nearest-centroid), `decoding_r.csv` (2024-08, writer commented out).
4. **Fit:** `rdm_max_cont_hn`, see §3 (open task).

Dependencies as found:

| Notebook | Runs on | Imports | Input files | Writes to |
|---|---|---|---|---|
| behavFig1 (Fig 1B, 1D, magjudge + cognitive×PMC-RDM matrices) | Mac | plotting, `utils.statistics.sig_stars`, numrisk `get_data`, `measures_registry` | BIDS magjudge events, `subjects_recruit_scan_scanned-final.csv`, `probit_model-2_trace.netcdf`, `model-rdm_full_cont_hn_trace.nc`, `magjudge_raw_correct_rt.csv`, everything `load_all()` reads | Desktop + Obsidian |
| neuralFig1_v2 (Fig 2, nPRF) | VM | plotting, `utils.statistics`, `utils.surfaces.get_NPC_mask`; neuromaps; `wb_command` + HCPpipelines `resample_fsaverage` | `encoding_model.denoise` R² (fsaverage → fsLR32k, fsaverage5 check, native T1w check), NPC surface + `ips_masks` volume masks, PFM vertex areas, `/mnt_03/.../group_assignment.csv` | `paper_materials/` directly |
| neuralFig2 (Fig 3, PFM) | VM | `pfm/config.ATLAS_NETWORK_NAMES`, `pfm/utils_01`, plotting, `utils.statistics`, `utils.surfaces` | `pfm_fslr/atlases/ca19magjudgeDDnr…npz`, per-subject `consensus_ref-ca19magjudgeDDnr_communities.npz`, `cm_meta.npz`, vertex areas, neuromaps fsLR, `BIDS_ROOT_LARGE/group_assignment.csv` | `paper_materials/` directly |
| combFig1 (Fig 4, Williams) | Mac | plotting, `sig_stars`, `measures_registry` | bauerV4 `rdm_full` CSV, cognitive CSVs, `decoding_r`, `nPRF_r2area`, `netsPFM_indArea_NPC`, `netsPFM_DANpatches_refAtlas-…` | Desktop + Obsidian |

Status 2026-11-11: behavFig1 → `analysis/02_behaviour_pmc.py` (Fig 1E, Supp Figs 1–2) + `analysis/01_behaviour_raw_probit.py` (Fig 1B). combFig1 → `analysis/notebooks/fig4_behaviour_neural.ipynb` (behaviour from the repo, neural inputs interim via `config.INTERIM_NEURAL_FILES`, `L_frontal-lateral` dropped). All run in the `dyscalculic_ddm` env (Fig 4 notebook: run its cells as plain Python or in Jupyter -- under nbconvert the kernel hung at 100% CPU, cause unknown); pingouin replaced by `analysis/correlations.py` (identical to 1e-15).

Also to fix when porting:
- [ ] neuralFig2: switch from nearest-centroid to territory matching; drop the `L_frontal-lateral` panel (`topStats`) and column (combFig1 matrix); save per-subject NPC network areas and patch sizes.
- [ ] Subject sets: nPRF excludes sub-03 (n = 65); neuralFig2 uses all 66 (the comment about excluding sub-05 doesn't match the code); combFig1 uses all available cases per pair. Write the rule in one place.
- [ ] One `group_assignment.csv` (the notebooks read two different copies).
- [ ] Commit `paperDD_neuralFig1_v2.ipynb` + `plotting.py` changes in `parietal_patterns`, and `paperDD_labelling_sensitivity.py` in `pfm_pattern_pipeline`, then tag `pfm_pattern_pipeline`.
- [ ] Tables only displayed in the notebooks (behaviour matrix results, cognitive×PMC-RDM, fsaverage5 ρ, native-T1w stats) must be saved.

## 5. Inventory — where the paper's analyses live now

| Paper item | Current location | Notes |
|---|---|---|
| Behaviour model fits | `ruffgroup/dyscalculic_ddm` + cluster traces | see §3 |
| Old bauer models, probit | `numrisk/numrisk/behavior_magjudge/` (`probit_model1.ipynb`, `utils_02.py`) | README there is out of date ("symbolic" task) |
| nPRF fit / decode | `numrisk/numrisk/fmri_analysis/encoding_model/` | see §4 |
| nPRF group stats, Fig 2 | `parietal_patterns/prep_results/paperDD_neuralFig1_v2.ipynb` (sciencecloud) | fsLR 32k; see §5a |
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
