"""Methods, "Statistical power and robustness": sensitivity of the design.

    python analysis/07_power_sensitivity.py

Environment: either (needs statsmodels only).

Smallest effect detectable with 80% power at two-sided alpha = .05:
- group differences (Mann-Whitney U): t-test power with the sample size scaled by the
  asymptotic relative efficiency (ARE) of U vs t, 3/pi under normality; worst case
  ARE = 0.864 (lower bound over all distributions);
- partial Spearman correlations (one covariate): Fisher z with the sample size scaled by
  the ARE of Spearman vs Pearson, 9/pi^2.
Group sizes from GROUP_FILE; n for correlations = all subjects minus NPRF_EXCLUDE (the
smallest n in Fig 4).

Output: section 'power_sensitivity' of config.NUMBERS_FILE.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.power import TTestIndPower

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import config  # noqa: E402
from paper_numbers import write_section  # noqa: E402

ALPHA, POWER = 0.05, 0.80
ARE_U = 3 / np.pi
ARE_U_MIN = 0.864
ARE_SPEARMAN = 9 / np.pi ** 2


def min_d(n_per_group, are):
    return TTestIndPower().solve_power(nobs1=n_per_group * are, ratio=1, alpha=ALPHA,
                                       power=POWER, alternative='two-sided')


def min_rho(n, n_covar=1, are=ARE_SPEARMAN):
    z = (norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)) / np.sqrt(n * are - 3 - n_covar)
    return np.tanh(z)


def main():
    groups = pd.read_csv(config.GROUP_FILE)['group']
    n_group = int(groups.value_counts().min())
    n_corr = int(len(groups) - len(config.NPRF_EXCLUDE))
    values = {
        'alpha': ALPHA, 'power': POWER, 'n_per_group': n_group, 'n_correlations': n_corr,
        'min_d_mann_whitney': float(min_d(n_group, ARE_U)),
        'min_d_mann_whitney_worst_case': float(min_d(n_group, ARE_U_MIN)),
        'min_abs_rho_partial_spearman': float(min_rho(n_corr)),
        'are': {'mann_whitney': ARE_U, 'mann_whitney_worst_case': ARE_U_MIN, 'spearman': ARE_SPEARMAN},
    }
    write_section('power_sensitivity', __file__, {'groups': str(config.GROUP_FILE)}, values)
    print(f"d = {values['min_d_mann_whitney']:.2f} (worst case {values['min_d_mann_whitney_worst_case']:.2f}), "
          f"|rho| = {values['min_abs_rho_partial_spearman']:.2f} (n = {n_corr})")


if __name__ == '__main__':
    main()
