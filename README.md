# domains_dyscalculia

This repository contains all code and information needed to reproduce the results of

> **Renkert M, de Hollander G, Biegel C, Valk SL, Kucian K\*, Ruff CC\*.** Domain-specific and domain-general signatures of dyscalculia in computational models of behavior and parietal cortex. *bioRxiv* (2026). doi: [10.64898/2026.10.08.757623](https://www.biorxiv.org/content/10.64898/2026.10.08.757623v1)
>
> \* shared last authorship

Every number, figure and table in the paper and its supplement is produced by a script in this repository. [`RESULTS_MAP.md`](RESULTS_MAP.md) lists which script and which input file produce each one.

> **Status: work in progress.** The repository is being assembled; see [`PLAN.md`](PLAN.md).

---

## Overview

We compared 33 adolescents and young adults with developmental dyscalculia and 33 matched controls performing a sequential non-symbolic numerosity comparison task during fMRI, using

- a Bayesian perceptual memory choice model with a racing-diffusion response layer (PMC-RDM), fit with [bauer](https://github.com/ruffgroup/bauer) `v0.4.0`;
- numerical population receptive field (nPRF) modelling, fit with [braincoder](https://github.com/Gilles86/braincoder);
- individualized functional network maps from precision functional mapping, produced with [pfm_pattern_pipeline](https://github.com/mrenke/pfm_pattern_pipeline).

## Repository structure

```
pipelines/   steps that produce derivatives from the raw data (cluster / cloud)
analysis/    steps that produce every paper result from the derivatives (local)
results/     numbers.json — every number quoted in the paper
figures/     generated figures
```

## Reproducing the results

*TODO: environment setup, data access, and the command sequence.*

## Data availability

*TODO: what is shared (raw data / derivatives), where, and under which conditions.*

## Citation

If you use this code, please cite the paper above. *TODO: Zenodo DOI for this code release.*

## License

*TODO*
