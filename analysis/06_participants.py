"""Table 1: participant demographics and standardized test performance by group.

    python analysis/06_participants.py

Environment: either (pandas, scipy).

Inputs (config.py): GROUP_FILE, PARTICIPANTS_FILE (BIDS participants.tsv: age, sex),
COGNITIVE_FILES (IDS-2 IQ, DEMAT with math anxiety/confidence, Corsi span, Panamath).
Group tests as everywhere: t-test if the pooled measure passes normaltest (alpha .05), else
Mann-Whitney U (two-sided).

Outputs: OUT_BEHAVIOUR/table1_participants.csv, section 'participants' of config.NUMBERS_FILE.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import config  # noqa: E402
from paper_numbers import write_section  # noqa: E402
from pfm_maps.stats import between_group_comparison  # noqa: E402

MEASURES = {
    'age': 'Age (years)',
    'me': 'IQ screener (visuospatial reasoning)',
    'kn': 'IQ screener (verbal)',
    'erfassungsspanne': 'Visuospatial short-term memory (Corsi span)',
    'skill_score': 'Mathematical achievement (DEMAT)',
    'anx_mean': 'Math anxiety',
    'conf_mean': 'Math confidence',
    'weber_fraction': 'Panamath (Weber fraction)',
}


def load():
    f = config.COGNITIVE_FILES
    groups = pd.read_csv(config.GROUP_FILE).set_index('subject')['group']
    demo = pd.read_csv(config.PARTICIPANTS_FILE, sep='\t', usecols=['participant_id', 'age', 'sex'])
    demo.index = demo.pop('participant_id').str.removeprefix('sub-').astype(int).rename('subject')
    iq = pd.read_csv(f['iq']).set_index('subject')[['me', 'kn']]
    math = pd.read_csv(f['math']).set_index('subject')[['skill_score', 'anx_mean', 'conf_mean']]
    corsi = pd.read_csv(f['corsi']).set_index('subject')[['erfassungsspanne']]
    pana = (pd.read_csv(f['panamath']).rename(columns={'Subject ID': 'subject'}).set_index('subject')
            .drop(index=999, errors='ignore')[['Weber Fraction']]
            .rename(columns={'Weber Fraction': 'weber_fraction'}))
    return pd.concat([groups, demo, iq, math, corsi, pana], axis=1, join='outer').loc[groups.index]


def main():
    df = load()
    values, rows = {}, []
    g = {grp: df[df['group'] == grp] for grp in (0, 1)}
    values['gender_f_m'] = {name: [int((g[grp]['sex'] == 'F').sum()), int((g[grp]['sex'] == 'M').sum())]
                            for grp, name in [(0, 'control'), (1, 'dyscalculia')]}
    rows.append({'Measure': 'Gender (f / m)',
                 'Control (mean ± SD)': '{} / {}'.format(*values['gender_f_m']['control']),
                 'Dyscalculia (mean ± SD)': '{} / {}'.format(*values['gender_f_m']['dyscalculia']),
                 'Statistic': '-', 'p': '-'})
    for m, label in MEASURES.items():
        sub = df[[m, 'group']].dropna()
        stat, term = between_group_comparison(sub, m)
        c, d = sub.loc[sub['group'] == 0, m], sub.loc[sub['group'] == 1, m]
        dof = len(c) + len(d) - 2
        values[m] = {'test': 't-test' if term == 't' else 'Mann-Whitney U',
                     'statistic': float(stat.statistic), 'p': float(stat.pvalue), 'df': dof,
                     'control': {'mean': float(c.mean()), 'sd': float(c.std()), 'n': int(len(c))},
                     'dyscalculia': {'mean': float(d.mean()), 'sd': float(d.std()), 'n': int(len(d))}}
        st = f't({dof}) = {stat.statistic:.2f}' if term == 't' else f'U({len(c)}, {len(d)}) = {stat.statistic:.2f}'
        rows.append({'Measure': label,
                     'Control (mean ± SD)': f'{c.mean():.2f} ± {c.std():.2f}',
                     'Dyscalculia (mean ± SD)': f'{d.mean():.2f} ± {d.std():.2f}',
                     'Statistic': st, 'p': '< 0.001' if stat.pvalue < 0.0005 else f'{stat.pvalue:.3f}'})
    out = Path(config.OUT_BEHAVIOUR)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'table1_participants.csv', index=False)
    write_section('participants', __file__,
                  {'groups': str(config.GROUP_FILE), 'participants': str(config.PARTICIPANTS_FILE),
                   **{k: str(v) for k, v in config.COGNITIVE_FILES.items()}}, values)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
