"""Map nPRF parameter maps (default R²) from the T1w volume directly to fsLR 32k.

    python r2_to_fslr.py [SUB ...] [--bids_folder B] [--par r2] [--out_dir D]

Same two steps as the PFM pipeline (pipelines/pfm/02_surface_cifti.py), so the R² maps and
the network maps share one surface mapping: ribbon-constrained sampling onto the subject's
midthickness (fMRIPrep surfaces), then resampling to fsLR 32k via the subject's FreeSurfer
sphere.reg and the HCP fs_LR-deformed_to-fsaverage sphere (ADAP_BARY_AREA, area-corrected
with the subject's and the fsLR midthickness).

In:  derivatives/encoding_model.denoise/sub-XX/ses-1/func/sub-XX_ses-1_desc-<par>.optim_space-T1w_pars.nii.gz
Out: same folder (or --out_dir), sub-XX_ses-1_desc-<par>.optim_space-fsLR_den-32k_hemi-<L|R>.func.gii
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

WB = '/home/ubuntu/workbench/bin_linux64/wb_command'
HCP = Path('/home/ubuntu/git/HCPpipelines/global/templates/standard_mesh_atlases/resample_fsaverage')
FSLR_SPHERE = {h: HCP / f'fs_LR-deformed_to-fsaverage.{h}.sphere.32k_fs_LR.surf.gii' for h in 'LR'}
FSLR_MIDTHICK = {h: Path('/home/ubuntu/neuromaps-data/atlases/fsLR') /
                 f'tpl-fsLR_den-32k_hemi-{h}_midthickness.surf.gii' for h in 'LR'}


def wb(*args):
    subprocess.run([WB, *map(str, args)], check=True, capture_output=True)


def to_fslr(sub, bids, par, out_dir=None):
    s = f'sub-{int(sub):02d}'
    func = bids / 'derivatives' / 'encoding_model.denoise' / s / 'ses-1' / 'func'
    anat = bids / 'derivatives' / 'fmriprep' / s / 'ses-1' / 'anat'
    fs_surf = bids / 'derivatives' / 'freesurfer' / s / 'surf'
    vol = func / f'{s}_ses-1_desc-{par}.optim_space-T1w_pars.nii.gz'
    out_dir = Path(out_dir) if out_dir else func
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for hemi, fs in [('L', 'lh'), ('R', 'rh')]:
            surf = {k: anat / f'{s}_ses-1_hemi-{hemi}_{k}.surf.gii'
                    for k in ('midthickness', 'smoothwm', 'pial')}
            native = Path(tmp) / f'{hemi}.func.gii'
            out = out_dir / f'{s}_ses-1_desc-{par}.optim_space-fsLR_den-32k_hemi-{hemi}.func.gii'
            wb('-volume-to-surface-mapping', vol, surf['midthickness'], native,
               '-ribbon-constrained', surf['smoothwm'], surf['pial'])
            wb('-metric-resample', native, fs_surf / f'{fs}.sphere.reg.surf.gii', FSLR_SPHERE[hemi],
               'ADAP_BARY_AREA', out, '-area-surfs', surf['midthickness'], FSLR_MIDTHICK[hemi])
    return out_dir


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('subjects', nargs='*', type=int, default=list(range(1, 67)))
    ap.add_argument('--bids_folder', type=Path, default=Path('/mnt_03/ds-dnumrisk'))
    ap.add_argument('--par', default='r2')
    ap.add_argument('--out_dir', default=None)
    a = ap.parse_args()
    for sub in a.subjects:
        try:
            to_fslr(sub, a.bids_folder, a.par, a.out_dir)
            print(f'sub-{sub:02d} done')
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            print(f'sub-{sub:02d} skipped: {e}')
