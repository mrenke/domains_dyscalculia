# nPRF pipeline

Single-trial GLM, numerical population receptive field (nPRF) model and decoding for the
first stimulus of the magnitude-comparison task, per subject. Copied from
`mrenke/numrisk` @ `b95fc6a` (`numrisk/fmri_analysis/`, plus the `numrisk.utils` they import).

```bash
B=/path/to/ds-dnumrisk
python fit_glm_denoise.py SUB --bids_folder $B                       # 1. GLMsingle single-trial betas
python fit_nprf.py SUB --bids_folder $B --denoise                    # 2a. nPRF fit → R² maps (Fig 2)
python fit_nprf_cv.py SUB --bids_folder $B --denoise                 # 2b. cross-validated nPRF fit
python decode_select_voxels_cv.py SUB --bids_folder $B --denoise --mask NPC_R   # 3. decoding
python nPRFparams_to_surf.py SUB --bids_folder $B                    # 4. R² maps to fsaverage
```

The paper reports R² in fsLR 32k: `analysis/03_nprf.py` resamples the fsaverage maps of
step 4 with Connectome Workbench (`wb_command -metric-resample`, HCP `resample_fsaverage`
spheres, ADAP_BARY_AREA).

Outputs under `derivatives/`: `glm_stim1.denoise/`, `encoding_model.denoise/` (R² maps,
volume + surface), `encoding_model.cv.denoise/`, `decoded_pdfs_stim1.volume.cv_vselect.denoise/`.

Requires the neural environment with braincoder, GLMsingle and nilearn.
