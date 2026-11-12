"""Resample nPRF parameter maps (default R²) from fsaverage (164k) to fsLR 32k.

    python r2_fsaverage_to_fslr.py [SUB ...] [--bids_folder B] [--par r2]

Last step of the surface route used in the paper: T1w volume → fsnative → fsaverage
(nPRFparams_to_surf.py) → fsLR 32k (this script). HCP standard resampling with Connectome
Workbench: fsaverage_std_sphere → fs_LR-deformed_to-fsaverage sphere, ADAP_BARY_AREA,
area-corrected with the group-average midthickness vertex areas.

In:  derivatives/encoding_model.denoise/sub-XX/ses-1/func/sub-XX_ses-1_desc-<par>.optim.nilearn_space-fsaverage_hemi-<L|R>.func.gii
Out: same folder, sub-XX_ses-1_desc-<par>.optim_space-fsLR_den-32k_hemi-<L|R>.func.gii
"""
import argparse
import subprocess
from pathlib import Path

WB = '/home/ubuntu/workbench/bin_linux64/wb_command'
R = Path('/home/ubuntu/git/HCPpipelines/global/templates/standard_mesh_atlases/resample_fsaverage')


def to_fslr(sub, bids, par):
    s = f'sub-{int(sub):02d}'
    func = bids / 'derivatives' / 'encoding_model.denoise' / s / 'ses-1' / 'func'
    for h in 'LR':
        subprocess.run([
            WB, '-metric-resample',
            func / f'{s}_ses-1_desc-{par}.optim.nilearn_space-fsaverage_hemi-{h}.func.gii',
            R / f'fsaverage_std_sphere.{h}.164k_fsavg_{h}.surf.gii',
            R / f'fs_LR-deformed_to-fsaverage.{h}.sphere.32k_fs_LR.surf.gii',
            'ADAP_BARY_AREA',
            func / f'{s}_ses-1_desc-{par}.optim_space-fsLR_den-32k_hemi-{h}.func.gii',
            '-area-metrics',
            R / f'fsaverage.{h}.midthickness_va_avg.164k_fsavg_{h}.shape.gii',
            R / f'fs_LR.{h}.midthickness_va_avg.32k_fs_LR.shape.gii',
        ], check=True, capture_output=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('subjects', nargs='*', type=int, default=list(range(1, 67)))
    ap.add_argument('--bids_folder', type=Path, default=Path('/mnt_03/ds-dnumrisk'))
    ap.add_argument('--par', default='r2')
    a = ap.parse_args()
    for sub in a.subjects:
        try:
            to_fslr(sub, a.bids_folder, a.par)
            print(f'sub-{sub:02d} done')
        except subprocess.CalledProcessError as e:
            print(f'sub-{sub:02d} skipped: {e.stderr.decode()[:120]}')
