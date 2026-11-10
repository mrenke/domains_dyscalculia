# domains_dyscalculia

Study repo for the dyscalculia paper (DNumRisk dataset, 33 DD / 33 controls). **Goal: every number, figure and table in the paper and supplement can be reproduced from this repo, and each one traces to exactly one script and one input file.**

Read `PLAN.md` first. It has the architecture, the inventory of where analyses live now, and the open points.

## Architecture (short)
- `pipelines/` — cluster/cloud steps producing derivatives: extracted PMC-RDM model code (from `ruffgroup/dyscalculic_ddm`, bauer **v0.4.0** tag only), nPRF fit/decode (from `numrisk/fmri_analysis/encoding_model/`).
- `analysis/` — local, reads derivatives only, writes `results/numbers.json` + figures.
- PFM maps come from the separate repo `mrenke/pfm_pattern_pipeline` (pinned tag). Group comparisons on the maps live here.

## Rules
- Main PMC-RDM results come from the **full-drift fit `rdm_max_cont_hn`** (group term on all 6 params). The v1 preprint mixed this with `rdm_full_cont_hn`, so never mix fits.
- The task is **non-symbolic** magnitude comparison ("coin clouds"). Some older READMEs wrongly say symbolic.
- No data, traces or derivatives in git (see `.gitignore`). Paths go in one `config.py`.
- Local only until Maike decides on GitHub owner (`mrenke` vs `ruffgroup`). Don't push or create remotes.

## Where things are
- Traces: `sciencecluster:/shares/zne.uzh/gdehol/dyscalculic_ddm/` (local copies in `~/data/ds-dnumrisk/derivatives/cogmodels_magjudge/`).
- PFM / nPRF derivatives and the current analysis notebooks (`parietal_patterns/prep_results/`): sciencecloud VM.
- Paper revision (text lives in a Google Doc): `~/Desktop/DNumRisk/paper_submission/REVISION_v2.md`.
