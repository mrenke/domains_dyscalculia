# domains_dyscalculia

Analysis code for

> **Renkert M, de Hollander G, Biegel C, Valk SL, Kucian K\*, Ruff CC\*.** Numerical and domain-general signatures of dyscalculia in cognition and parietal cortex.
>
> \* shared last authorship

An earlier version is available as a preprint: *bioRxiv* (2026), doi: [10.64898/2026.10.08.757623](https://www.biorxiv.org/content/10.64898/2026.10.08.757623v1).

## Overview

We compared 33 adolescents and young adults with developmental dyscalculia and 33 matched controls performing a sequential non-symbolic numerosity comparison task during fMRI, using

- a Bayesian perceptual memory choice model with a racing-diffusion response layer (PMC-RDM), fit with [bauer](https://github.com/ruffgroup/bauer/tree/v0.4.0) `v0.4.0`;
- numerical population receptive field (nPRF) modelling, fit with [braincoder](https://github.com/Gilles86/braincoder);
- individualized functional network maps from precision functional mapping (`pipelines/pfm/`).

## Repository structure

```
config.py    all data paths of the analysis scripts
envs/        conda environments (behaviour.yml, neural.yml)
pipelines/   steps that produce derivatives from the raw data (cluster / cloud)
analysis/    steps that produce the paper results from the derivatives
```

## Which script produces what

| Paper item | Script | Environment |
|---|---|---|
| Cognitive model fits (PMC-RDM, DDM, choice-only PMC) | `pipelines/behaviour_model/fit_bauer.py`, models in `models.py` | behaviour |
| Probit model fit | `pipelines/behaviour_model/fit_probit.py` | needs bambi |
| Single-trial GLM, nPRF fit, decoding | `pipelines/nprf/` | neural |
| Individual network maps | `pipelines/pfm/` | neural |
| Fig. 1B, probit results, missed deadlines | `analysis/01_behaviour_raw_probit.py` | behaviour |
| Fig. 1E, Supp. Table 1, Supp. Figs. 1-2, Supp. Note 1 | `analysis/02_behaviour_pmc.py` | behaviour |
| Fig. 2, Supp. Table 2 | `analysis/03_nprf.py` | neural |
| Fig. 3, Supp. Tables 3-5 | `analysis/04_pfm_networks.py` | neural |
| Fig. 4 | `analysis/05_brain_behaviour.py` | behaviour |
| Table 1 | `analysis/06_participants.py` | either |
| Sensitivity analysis | `analysis/07_power_sensitivity.py` | either |
| Supp. Fig. 3 | `analysis/supplement/supp_fig3_dan_nprf_overlay.py` | neural |
| Supp. Fig. 4 | `analysis/supplement/supp_fig4_rdm_vs_ddm.py` | behaviour |

The simulation behind Supp. Fig. 5 is not included yet.

## Running the analysis

1. Create the environments: `conda env create -f envs/behaviour.yml` and `conda env create -f envs/neural.yml` (exported on Linux).
2. Set the data folder: `export DNUMRISK_ROOT=/path/to/ds-dnumrisk`.
3. Run `01`, `02`, `03` and `04` in `analysis/`, then `05`, which reads their per-subject output. `06` and `07` can be run separately. The supplement scripts come after `02` (Supp. Fig. 4) and `04` (Supp. Fig. 3).

The scripts in `pipelines/` contain the paths of the machines they were run on. Adapt these before running them.

## Data

This repository contains code only. It does not include participant data, derivatives or model traces.

## License

[MIT](LICENSE)
