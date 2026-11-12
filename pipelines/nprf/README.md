# nPRF pipeline

Single-trial GLM, numerical population receptive field (nPRF) model and decoding for the
first stimulus of the magnitude-comparison task, per subject. Notes:
`numrisk/numrisk/fmri_analysis/encoding_model/OVERVIEW.md`.

```bash
B=/path/to/ds-dnumrisk
python fit_glm_denoise.py SUB --bids_folder $B                       # 1. GLMsingle single-trial betas
python fit_nprf.py SUB --bids_folder $B --denoise                    # 2a. nPRF fit → R² maps
python fit_nprf_cv.py SUB --bids_folder $B --denoise                 # 2b. cross-validated nPRF fit
python decode_select_voxels_cv.py SUB --bids_folder $B --denoise --mask NPC_R   # 3. decoding
python r2_to_fslr.py SUB --bids_folder $B                           # 4. R² maps, T1w → fsLR 32k
```

Requires braincoder, GLMsingle, nilearn and Connectome Workbench (`wb_command`).
