# nPRF pipeline

Single-trial GLM, numerical population receptive field (nPRF) model and decoding for the
first stimulus of the magnitude-comparison task, per subject. Steps 1–3 are copied from
`mrenke/numrisk` @ `b95fc6a` (`numrisk/fmri_analysis/`, plus the `numrisk.utils` they import);
step 4 was written here.

```bash
B=/path/to/ds-dnumrisk
python fit_glm_denoise.py SUB --bids_folder $B                       # 1. GLMsingle single-trial betas
python fit_nprf.py SUB --bids_folder $B --denoise                    # 2a. nPRF fit → R² maps (Fig 2)
python fit_nprf_cv.py SUB --bids_folder $B --denoise                 # 2b. cross-validated nPRF fit
python decode_select_voxels_cv.py SUB --bids_folder $B --denoise --mask NPC_R   # 3. decoding
python r2_to_fslr.py SUB --bids_folder $B                           # 4. R² maps, T1w → fsLR 32k
```

Step 4 maps the T1w R² volume directly to fsLR 32k, as the PFM pipeline maps the BOLD data
(`pipelines/pfm/02_surface_cifti.py`): ribbon-constrained sampling onto the subject's
surface, then resampling via the subject's sphere registration (Connectome Workbench).

Outputs under `derivatives/`: `glm_stim1.denoise/`, `encoding_model.denoise/` (R² maps in
T1w, `*_desc-r2.optim_space-T1w_pars.nii.gz`, and fsLR 32k,
`*_desc-r2.optim_space-fsLR_den-32k_hemi-{L,R}.func.gii`), `encoding_model.cv.denoise/`,
`decoded_pdfs_stim1.volume.cv_vselect.denoise/`.

Requires the neural environment with braincoder, GLMsingle and nilearn; step 4 also
Connectome Workbench (`wb_command`), the subjects' fMRIPrep surfaces and FreeSurfer
`sphere.reg`, and the HCP `standard_mesh_atlases` (`resample_fsaverage`).
