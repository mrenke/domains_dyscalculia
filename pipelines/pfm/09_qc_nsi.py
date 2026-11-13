#!/usr/bin/env python3
"""
Step 9 — Data-quality QC with PFM-NSI (Network Similarity Index; Lynch et al. 2026).

Runs `pfm-nsi run` (https://github.com/cjl2007/pfm-nsi, installed in numrefields) on
the step-02 concat CIFTI — the same timeseries step 03 / Infomap use (denoised,
censored frames excised, smoothed σ = 2.55 mm). See docs/QC_pfm_nsi.md for caveats
(smoothing, task data, usability cutoffs).

  --sparse-frac: 0.25 if T ≤ 2000 frames else 0.10 (package recommendation).

Saved (OUTPUT_ROOT/sub-XX/qc_nsi/, prefix sub-XX_ses-1[_task-<task>]):
  *_usability.json              summary_nsi, p_hat, ci95, decision
  *_nsi.npz, *_network_hist_summary.csv/.json, *_structure_hist_summary.csv/.json, PNGs
With --collect, one row per subject (all subjects with a usability.json):
  OUTPUT_ROOT/qc_nsi/qc_nsi_summary[_task-<task>].csv
    subject, group, summary_nsi, median_nsi, mean_nsi, p_hat, ci95_lo, ci95_hi,
    decision, n_runs, n_frames, retained_min (frames in the concat CIFTI × TR)

Usage:
  python 09_qc_nsi.py --all --collect     # every subject with a concat CIFTI, then the group table

--max-min N: NSI on the first N retained minutes only (round(N·60/TR) frames of the concat
CIFTI) → qc_nsi_dur-<N>min/ and qc_nsi_summary_dur-<N>min.csv. Subjects with less
data are skipped. For comparing tasks / datasets at equal data quantity (NSI rises with
retained minutes).
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
import nibabel as nib
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import BIDS_ROOT, OUTPUT_ROOT, RUNS, SESSION, TR, WB_COMMAND

# settings of the later pipeline config this step was written for (single task, 66 subjects)
TASK_ENTITY = ''
ALL_SUBJECTS, EXCLUDE_SUBJECTS = list(range(1, 67)), {}
GROUP_NAMES = {0: 'TD', 1: 'DD'}


def fslr_stem(name: str) -> str:
    return f'{name}_{SESSION}_space-fsLR32k'


def get_runs(subject: str) -> list:
    return list(RUNS)


def get_groups() -> dict:
    g = pd.read_csv(BIDS_ROOT / 'group_assignment.csv')
    return {f'sub-{int(s):02d}': int(v) for s, v in zip(g['subject'], g['group'])}

PFM_NSI = Path(sys.executable).parent / 'pfm-nsi'   # CLI from the same conda env
SPARSE_FRAC_MAX_T = 2000


def concat_cifti(subject: str) -> Path:
    return (OUTPUT_ROOT / subject / 'cifti' /
            f'{fslr_stem(subject)}_bold_concat.dtseries.nii')


def dur_tag(max_min: float | None) -> str:
    return f'_dur-{max_min:g}min' if max_min else ''


def qc_dir(subject: str, max_min: float | None = None) -> Path:
    return OUTPUT_ROOT / subject / f'qc_nsi{dur_tag(max_min)}'


def qc_prefix(subject: str) -> str:
    return f'{subject}_{SESSION}{TASK_ENTITY}'


def usability_json(subject: str, max_min: float | None = None) -> Path:
    return qc_dir(subject, max_min) / f'{qc_prefix(subject)}_usability.json'


def max_frames(max_min: float | None) -> int | None:
    return round(max_min * 60 / TR) if max_min else None


def n_frames(cifti: Path) -> int:
    """Number of timepoints, from the header only."""
    return nib.load(cifti).shape[0]


def run_subject(subject: str, force: bool = False, max_min: float | None = None) -> bool:
    cifti = concat_cifti(subject)
    if not cifti.exists():
        print(f'[{subject}] no concat CIFTI (run step 02 first) — skip')
        return False
    out_json = usability_json(subject, max_min)
    if out_json.exists() and not force:
        print(f'[{subject}] [skip] {out_json.parent.name}/{out_json.name} already exists')
        return True

    T = n_frames(cifti)
    n_max = max_frames(max_min)
    if n_max and T < n_max:
        print(f'[{subject}] only {T} frames ({T * TR / 60:.1f} min) < {max_min:g} min — skip')
        return True
    T = n_max or T
    sparse_frac = 0.25 if T <= SPARSE_FRAC_MAX_T else 0.10
    out_dir = qc_dir(subject, max_min)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[{subject}] T = {T} frames, --sparse-frac {sparse_frac}')
    t0 = time.perf_counter()
    log = out_dir / f'{qc_prefix(subject)}_pfm-nsi.log'
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp, open(log, 'w') as fh:
        if n_max:   # first n_max frames only
            cut = Path(tmp) / f'{qc_prefix(subject)}_dur-{max_min:g}min.dtseries.nii'
            subprocess.run([WB_COMMAND, '-cifti-merge', str(cut), '-cifti', str(cifti),
                            '-column', '1', '-up-to', str(n_max)], check=True)
            cifti = cut
        cmd = [str(PFM_NSI), 'run', '--cifti', str(cifti),
               '--outdir', str(out_dir), '--prefix', qc_prefix(subject),
               '--sparse-frac', str(sparse_frac)]
        result = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        print(f'[{subject}] FAILED (returncode {result.returncode}) — see {log}')
        return False
    u = json.loads(out_json.read_text())
    print(f'[{subject}] NSI = {u["summary_nsi"]:.3f}, P(usable) = {u["p_hat"]:.2f} '
          f'[{u["ci95"][0]:.2f}, {u["ci95"][1]:.2f}] → {u["decision"]} '
          f'({time.perf_counter() - t0:.1f} s)')
    return True


def collect(max_min: float | None = None) -> pd.DataFrame:
    groups = get_groups()
    rows = []
    for path in sorted(OUTPUT_ROOT.glob(f'sub-*/qc_nsi{dur_tag(max_min)}/sub-*_{SESSION}{TASK_ENTITY}_usability.json')):
        subject = path.parent.parent.name
        u = json.loads(path.read_text())
        T = n_frames(concat_cifti(subject))
        if max_min:
            T = min(T, max_frames(max_min))
        rows.append({
            'subject':      subject,
            'group':        GROUP_NAMES.get(groups.get(subject), ''),
            'summary_nsi':  u['summary_nsi'],
            'median_nsi':   u['nsi']['median_nsi'],
            'mean_nsi':     u['nsi']['mean_nsi'],
            'p_hat':        u['p_hat'],
            'ci95_lo':      u['ci95'][0],
            'ci95_hi':      u['ci95'][1],
            'decision':     u['decision'],
            'n_runs':       len(get_runs(subject)) if subject[4:].isdigit() else None,
            'n_frames':     T,
            'retained_min': round(T * TR / 60, 2),
        })
    df = pd.DataFrame(rows)
    out = OUTPUT_ROOT / 'qc_nsi' / f'qc_nsi_summary{TASK_ENTITY}{dur_tag(max_min)}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f'\n{len(df)} subjects → {out}')
    if len(df):
        print(df.groupby('group', dropna=False)[['summary_nsi', 'p_hat', 'retained_min']]
                .agg(['count', 'mean', 'std', 'min', 'max']).T.round(3).to_string())
        print('\n' + df['decision'].value_counts().to_string())
    return df


def parse_subject(s: str) -> str:
    s = s.removeprefix('sub-')
    return f'sub-{int(s):02d}' if s.isdigit() else f'sub-{s}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('subjects', nargs='*', help='1, 01, sub-01 (or average)')
    parser.add_argument('--all', action='store_true',
                        help='All ALL_SUBJECTS with a concat CIFTI (minus EXCLUDE_SUBJECTS)')
    parser.add_argument('--collect', action='store_true',
                        help='Build OUTPUT_ROOT/qc_nsi/qc_nsi_summary.csv')
    parser.add_argument('--force', action='store_true', help='Re-run even if output exists')
    parser.add_argument('--max-min', type=float, default=None,
                        help='NSI on the first N retained minutes only (→ qc_nsi_dur-<N>min/)')
    args = parser.parse_args()

    subjects = [parse_subject(s) for s in args.subjects]
    if args.all:
        subjects += [f'sub-{n:02d}' for n in ALL_SUBJECTS
                     if n not in EXCLUDE_SUBJECTS and concat_cifti(f'sub-{n:02d}').exists()]
    if not subjects and not args.collect:
        parser.error('give subjects, --all, or --collect')

    failed = [s for s in dict.fromkeys(subjects)
              if not run_subject(s, force=args.force, max_min=args.max_min)]
    if args.collect:
        collect(args.max_min)
    if failed:
        print(f'\nFailed / missing: {failed}')
        sys.exit(1)
