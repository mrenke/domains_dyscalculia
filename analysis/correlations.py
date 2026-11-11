"""Partial Spearman correlation matrices with FDR correction (Supp Figs 1-2, Fig 4).

Ported from paperDD_behavFig1 / paperDD_combFig1: every pair is a Spearman correlation
with group (0/1) partialled out, on complete cases for that pair; pairs with fewer than
MIN_N complete cases are left empty; Benjamini-Hochberg over the unique pairs.

The notebooks used pingouin.partial_corr(method='spearman') and pingouin.multicomp
('fdr_bh'). Same computation here without pingouin (not in the dyscalculic_ddm env):
rank every column, regress the covariate's ranks out of x and y, Pearson r of the residuals,
t-test with n - 2 - k df (k = 1 covariate). Checked against pingouin 0.5.5 (2026-11-11).
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

MIN_N = 10
MC_METHOD = 'fdr_bh'


def partial_spearman(x, y, covar):
    """Spearman rho between x and y with one covariate partialled out. Returns (rho, p, n)."""
    x, y, c = (stats.rankdata(np.asarray(v, dtype=float)) for v in (x, y, covar))
    design = np.c_[np.ones_like(c), c]
    res = lambda v: v - design @ np.linalg.lstsq(design, v, rcond=None)[0]
    r = float(np.corrcoef(res(x), res(y))[0, 1])
    n, k = len(x), 1
    dof = n - 2 - k
    t = r * np.sqrt(dof / (1 - r ** 2))
    return r, float(2 * stats.t.sf(abs(t), dof)), n


def _pair(df, x, y, covar):
    sub = df[[x, y, covar]].dropna()
    if len(sub) < MIN_N:
        return np.nan, np.nan, len(sub)
    return partial_spearman(sub[x], sub[y], sub[covar])


def _fdr(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method=MC_METHOD)[1]
    return out


def within_matrix(df, variables, covar='group'):
    """All unique pairs among `variables` (symmetric). Long table, one row per pair,
    FDR family = all unique pairs (not both triangles)."""
    rows = [(x, y, *_pair(df, x, y, covar)) for x, y in itertools.combinations(variables, 2)]
    out = pd.DataFrame(rows, columns=['a', 'b', 'rho', 'p', 'n'])
    out['p_fdr'] = _fdr(out['p'])
    return out


def cross_matrix(df, rows_vars, cols_vars, covar='group'):
    """Every row variable x every column variable (rectangular). FDR family = all cells."""
    rows = [(x, y, *_pair(df, x, y, covar)) for x in rows_vars for y in cols_vars]
    out = pd.DataFrame(rows, columns=['a', 'b', 'rho', 'p', 'n'])
    out['p_fdr'] = _fdr(out['p'])
    return out


def to_square(long, rows, cols, value):
    """Long pair table -> rows x cols matrix of `value` (filled symmetrically)."""
    m = pd.DataFrame(np.nan, index=rows, columns=cols)
    for r in long.itertuples():
        for a, b in [(r.a, r.b), (r.b, r.a)]:
            if a in m.index and b in m.columns:
                m.loc[a, b] = getattr(r, value)
    return m
