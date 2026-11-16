"""Effect sizes for the neural group comparisons (Methods, "Statistical power and robustness").

Cohen's d = (control - dyscalculia) / pooled SD, 95% CI from a percentile bootstrap within
groups (5,000 resamples).
"""
import numpy as np

N_BOOT = 5000


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp


def effect_size(df, m, n_boot=N_BOOT, seed=0):
    a, b = [df.loc[df['group'] == g, m].dropna().to_numpy() for g in (0, 1)]
    rng = np.random.default_rng(seed)
    boots = [cohen_d(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'d': float(cohen_d(a, b)), 'ci95': [float(lo), float(hi)], 'n_boot': n_boot}


def effect_sizes(df, measures):
    """{measure: effect_size}; df has a 'group' column (0/1)."""
    return {m: effect_size(df, m) for m in measures}
