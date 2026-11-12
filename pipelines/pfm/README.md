# PFM pipeline

Precision functional mapping after Gordon et al. (2017) in fsLR 32k: the individual network
maps used in the paper. Steps 01 (denoising) to 06 (individual vertex areas), as run for
this dataset. Copied from `mrenke/pfm_pattern_pipeline` @ `9cec5ed`; notes on this copy:
`pfm_pattern_pipeline/projects/dnumrisk/README.md`.

Run from this folder (the scripts import the local `config.py`, which holds the paths):

```bash
python run_pipeline.py                     # steps 01–04b, all subjects
python run_pipeline.py --steps 03 04 04b   # only some steps
python 06_comp_indVertexArea.py            # individual vertex areas
```

Outputs: `derivatives/pfm_fslr/sub-*/`. The analyses read
`networks/*_consensus_ref-ca19magjudgeDDnr_communities.npz` (reference named `caNets_DDnr`
in this code).

Requires the neural environment plus Connectome Workbench (`wb_command`), FreeSurfer
(`mris_convert`), Infomap and the HCP `standard_mesh_atlases`.
