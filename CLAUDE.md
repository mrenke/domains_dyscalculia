# domains_dyscalculia

Study repo for the dyscalculia paper (DNumRisk dataset, 33 DD / 33 controls). **Goal: every number, figure and table in the paper and supplement can be reproduced from this repo, and each one traces to exactly one script and one input file.**

Read `PLAN.md` first (setup, which script makes which paper item). Decisions, open points and where the original analyses live are kept **outside this repo** (it will be public): `~/git/parietal_patterns/prep_results/paperDD_DECISIONS.md`. Record new decisions there, not here; public files here (READMEs, docstrings) stay short with at most a pointer.

## Architecture (short)
- `pipelines/` — cluster/cloud steps producing derivatives: extracted PMC-RDM model code (from `ruffgroup/dyscalculic_ddm`, bauer **v0.4.0** tag only), nPRF fit/decode (from `numrisk/fmri_analysis/encoding_model/`).
- `analysis/` — local, reads derivatives only, writes figures, tables and the one numbers file into the versioned output folder (`config.OUTPUT_DIR`, `numbers.json` at its root). Each script owns one section of `numbers.json` (`analysis/paper_numbers.write_section`), recording its script and input file. Two conda envs, split by domain (each script's docstring names its env): **behaviour** = `dyscalculic_ddm` (bauer v0.4.0 tag, arviz 0.23) for `pipelines/behaviour_model/` and `analysis/01`, `02`, `05`; **neural** = `numrefields` (nibabel, nilearn, neuromaps) for `pipelines/nprf/`, `pipelines/pfm/` and `analysis/03`, `04`. PFM-map helpers: `analysis/pfm_maps/` (copied from `pfm_pattern_pipeline` v0.1.0, identical results); don't import `pfm_pattern_pipeline` here.
- PFM maps: produced by `pipelines/pfm/`, a frozen copy of `mrenke/pfm_pattern_pipeline` @ `9cec5ed` (that repo is still under construction and may stay private). Group comparisons on the maps live here.

## Rules
- **This repo becomes public with the paper — keep it brief.** READMEs and docstrings say what the code does and how to run it, plus at most a one-line pointer to internal notes. Don't log decisions, history or provenance here. Those go to: decisions and open points → `parietal_patterns/prep_results/paperDD_DECISIONS.md`; PFM pipeline copy → `pfm_pattern_pipeline/projects/dnumrisk/README.md`; nPRF copy → `numrisk/numrisk/fmri_analysis/encoding_model/OVERVIEW.md`. Outputs stay lean too (per-subject tables: only the measures of interest; no extra figures when a table suffices). Secondary parts (supplement starters) need not be polished. `PLAN.md` and this file are internal and get trimmed or removed at acceptance.
- **Behavioural fit:** every PMC-RDM number comes from `rdm_max_cont_hn` (group term on all 6 params): group level from the trace, subject level from `config.PMC_RDM_SUBJECT_PARAMS` (written by `analysis/02_behaviour_pmc.py`). Never use `rdm_full_cont_hn` or numrisk's `measures_registry` / `phenotype/magjudge_bauerV4-*` CSVs, and never mix fits in one output.
- **DAN patches:** plurality labelling (ref `ca19magjudgeDDnr`) + **territory** patch assignment (`analysis/pfm_maps/patches.match_patches(method='territory')`). Nearest-centroid is retired; L frontal-lateral finding removed from the main text.
- The task is **non-symbolic** magnitude comparison ("coin clouds"). Some older READMEs wrongly say symbolic.
- No data, traces or derivatives in git (see `.gitignore`). Paths go in one `config.py`.
- Remote: `github.com/mrenke/domains_dyscalculia` (origin). Push only when asked.
- Outputs (figures, tables, the one numbers file) go to a fresh versioned folder under `/mnt_AdaBD_largefiles/Data/SMILE_Data/DNumRisk/ds-dnumrisk/paper_materials/`, written only by this repo. Never write into the existing `paper_materials/` files (submitted version, old `caNets_DDnr` names).

## Where things are
- Traces: originals on `sciencecluster:/shares/zne.uzh/gdehol/dyscalculic_ddm/`; the ones this repo reads are set in `config.py` (VM: `ds-dnumrisk/derivatives/cogmodels_magjudge/` on the AdaBD share and on `/mnt_03`).
- PFM / nPRF derivatives and the current analysis notebooks (`parietal_patterns/prep_results/`): sciencecloud VM.
- Paper revision (text lives in a Google Doc): `~/Desktop/DNumRisk/paper_submission/REVISION_v2.md`.
