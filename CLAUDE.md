# domains_dyscalculia

Study repo for the dyscalculia paper (DNumRisk dataset, 33 DD / 33 controls). **Goal: every number, figure and table in the paper and supplement can be reproduced from this repo, and each one traces to exactly one script and one input file.**

Read `PLAN.md` first. It has the architecture, the inventory of where analyses live now, and the open points.

## Architecture (short)
- `pipelines/` — cluster/cloud steps producing derivatives: extracted PMC-RDM model code (from `ruffgroup/dyscalculic_ddm`, bauer **v0.4.0** tag only), nPRF fit/decode (from `numrisk/fmri_analysis/encoding_model/`).
- `analysis/` — local, reads derivatives only, writes figures, tables and the one numbers file into the versioned output folder (`config.OUTPUT_DIR`, `numbers.json` at its root). Each script owns one section of `numbers.json` (`analysis/paper_numbers.write_section`), recording its script and input file. Run with the `dyscalculic_ddm` conda env (bauer v0.4.0 tag, arviz 0.23).
- PFM maps come from the separate repo `mrenke/pfm_pattern_pipeline` (pinned tag). Group comparisons on the maps live here.

## Rules
- **Behavioural fit, target vs. current state.** Target: all PMC-RDM numbers (group-level and subject-level) come from the full-drift fit `rdm_max_cont_hn` (group term on all 6 params). Current state: the existing notebooks (behavFig1, combFig1) and the subject-level CSV (`phenotype/magjudge_bauerV4-rdm_full_cont_hn_sds.csv`, via numrisk `measures_registry` key `v4_rdm`) use `rdm_full_cont_hn`; only the w₀ group effect in v1 came from `rdm_max`. Switching is in progress: `analysis/02_behaviour_pmc.py` now writes Supp Table 1, Fig 1E and the subject-level CSV (`config.PMC_RDM_SUBJECT_PARAMS`) from `rdm_max`. Fig 4 / Supp Figs 1–2 / Supp Note 1 must read that CSV once ported. Never mix the two fits in one output.
- **DAN patches:** plurality labelling (ref `ca19magjudgeDDnr`) + **territory** patch assignment (`pfm_pattern_pipeline` `analysis.patches.match_patches(method='territory')`). Nearest-centroid is retired; L frontal-lateral finding removed from the main text.
- The task is **non-symbolic** magnitude comparison ("coin clouds"). Some older READMEs wrongly say symbolic.
- No data, traces or derivatives in git (see `.gitignore`). Paths go in one `config.py`.
- Remote: `github.com/mrenke/domains_dyscalculia` (origin). Push only when asked.
- Outputs (figures, tables, the one numbers file) go to a fresh versioned folder under `/mnt_AdaBD_largefiles/Data/SMILE_Data/DNumRisk/ds-dnumrisk/paper_materials/`, written only by this repo. Never write into the existing `paper_materials/` files (submitted version, old `caNets_DDnr` names).

## Where things are
- Traces: `sciencecluster:/shares/zne.uzh/gdehol/dyscalculic_ddm/` (local copies in `~/data/ds-dnumrisk/derivatives/cogmodels_magjudge/`).
- PFM / nPRF derivatives and the current analysis notebooks (`parietal_patterns/prep_results/`): sciencecloud VM.
- Paper revision (text lives in a Google Doc): `~/Desktop/DNumRisk/paper_submission/REVISION_v2.md`.
