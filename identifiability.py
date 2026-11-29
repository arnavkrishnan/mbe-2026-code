"""Practical identifiability (Section 5.2, Table 7): repeated least-squares fits
of all eight parameters to noisy synthetic observations of p and c.

    python identifiability.py          # summarize results/identifiability.csv
    python identifiability.py --fit    # redo the 40 fits first (about 5 min)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import qmc

import model

TRIALS = 40
STARTS = 8
NOISE = 0.05                      # multiplicative Gaussian noise
T_OBS = np.linspace(0.0, 40.0, 81)
OBSERVED = [3, 4]                 # p and c
BOUND = 0.5                       # parameters are fitted within +/-50% of baseline
TRUTH = np.array([model.PARAMS[k] for k in model.PARAM_ORDER])
LOWER, UPPER = (1 - BOUND) * TRUTH, (1 + BOUND) * TRUTH
CACHE = Path(__file__).resolve().parent / "results" / "identifiability.csv"


def trajectory(values):
    params = dict(zip(model.PARAM_ORDER, values))
    sol = solve_ivp(lambda t, y: model.state_rhs(np.maximum(y, 0.0), 0.0, params),
                    (T_OBS[0], T_OBS[-1]), model.INITIAL_STATE, t_eval=T_OBS,
                    method="RK45", rtol=1e-8, atol=1e-10)
    return sol.y.T if sol.success else None


def residuals(values, data):
    X = trajectory(values)
    if X is None:                 # failed integration: a large constant residual
        return np.full(data.size, 1e3)
    return (X[:, OBSERVED].T - data).ravel()


def fit_all():
    """Fit each noisy data set from eight Sobol-sequence starting points and keep
    the best fit. Returns the estimates, one row per trial."""
    rng = np.random.default_rng(0)
    starts = qmc.Sobol(d=TRUTH.size, scramble=True, seed=1)
    clean = trajectory(TRUTH)[:, OBSERVED].T
    estimates = np.empty((TRIALS, TRUTH.size))
    for trial in range(TRIALS):
        data = clean * (1.0 + rng.normal(0.0, NOISE, size=clean.shape))
        fits = [least_squares(residuals, x0, args=(data,), bounds=(LOWER, UPPER),
                              method="trf", max_nfev=200)
                for x0 in qmc.scale(starts.random(STARTS), LOWER, UPPER)]
        best = min(fits, key=lambda f: f.cost)
        estimates[trial] = best.x
        print(f"trial {trial + 1}/{TRIALS}: residual sum of squares {2 * best.cost:.4e}")
    CACHE.parent.mkdir(exist_ok=True)
    np.savetxt(CACHE, estimates, delimiter=",", header=",".join(model.PARAM_ORDER), comments="")
    return estimates


def summarize(estimates):
    rel = np.abs(estimates - TRUTH) / TRUTH
    upper = np.isclose(estimates, UPPER).sum(axis=0)
    lower = np.isclose(estimates, LOWER).sum(axis=0)
    median = np.median(estimates, axis=0) / TRUTH
    print(f"Table 7: estimation over {len(estimates)} trials")
    print(f"  {'':6s} {'error (%)':>9s} {'median/true':>11s} {'at a bound':>10s} {'upper':>6s} {'lower':>6s}")
    for j in np.argsort(rel.mean(axis=0)):
        print(f"  {model.PARAM_ORDER[j]:6s} {100 * rel[:, j].mean():9.1f} {median[j]:11.2f} "
              f"{upper[j] + lower[j]:10d} {upper[j]:6d} {lower[j]:6d}")


if __name__ == "__main__":
    if "--fit" in sys.argv:
        summarize(fit_all())
    else:
        summarize(np.loadtxt(CACHE, delimiter=",", skiprows=1))
