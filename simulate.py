"""Forward simulations of the dimensionless model (Section 4): the extinction
rule (Section 4.1), untreated dynamics and toxicity (Section 4.2), constant
dosing (Section 4.3) and mechanism ablations (Section 4.4, Table 6).

    python simulate.py
"""
import numpy as np
from scipy.integrate import solve_ivp

import model

P = model.PARAMS
TAU_FINAL = 200.0
TIME_GRID = np.linspace(0.0, TAU_FINAL, 20001)
S_FLOOR = 1e-9                    # extinction threshold for s (Section 4.1)
SEED = 1e-6                       # initial intoxicated biomass of the seeded ablation runs
TOL = dict(rtol=1e-11, atol=1e-12)
TOXICITY_SCALES = [0.25, 1.0, 4.0]
DOSES = np.linspace(0.0, 1.25, 5)
ABLATIONS = [
    ("None", {}),
    ("Pollutant toxicity", {"b_p": 0.0}),
    ("Toxin toxicity", {"b_c": 0.0}),
    ("Repair", {"gamma": 0.0}),
    ("Biological removal", {"eta": 0.0}),
]


def solve(params=P, x0=model.INITIAL_STATE, u=0.0, tau=TIME_GRID):
    """Integrate the model with LSODA on the grid tau.

    When s falls to S_FLOOR, it is set to zero and integration continues in the
    invariant set s = 0 (Section 4.1). Returns the states, an array of shape
    (len(tau), 5), and the extinction time (None if s stays above S_FLOOR).
    """
    def rhs(t, x):
        return model.state_rhs(np.maximum(x, 0.0), u, params)

    def hits_floor(t, x):
        return x[0] - S_FLOOR
    hits_floor.terminal, hits_floor.direction = True, -1

    X = np.empty((tau.size, 5))
    sol = solve_ivp(rhs, (tau[0], tau[-1]), x0, t_eval=tau, events=hits_floor,
                    method="LSODA", **TOL)
    if not sol.success:
        raise RuntimeError(sol.message)
    n = sol.y.shape[1]
    X[:n] = sol.y.T
    if not sol.t_events[0].size:
        return X, None
    t_ext = sol.t_events[0][0]
    x1 = sol.y_events[0][0].copy()
    x1[0] = 0.0
    sol = solve_ivp(rhs, (t_ext, tau[-1]), x1, t_eval=tau[n:], method="LSODA", **TOL)
    if not sol.success:
        raise RuntimeError(sol.message)
    X[n:] = sol.y.T
    return X, t_ext


def peaks(tau, f):
    """Times and heights of the local maxima of f, refined by parabolic interpolation."""
    k = np.nonzero((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:]))[0] + 1
    left, mid, right = f[k - 1], f[k], f[k + 1]
    shift = 0.5 * (left - right) / (left - 2 * mid + right)
    h = tau[1] - tau[0]
    return tau[k] + shift * h, mid - 0.25 * (left - right) * shift


def ablation_table():
    """Table 6: R_0 and the burden B = int_0^200 (i + p) for each removed
    mechanism, from the baseline initial state and with i(0) = SEED."""
    seeded = model.INITIAL_STATE.copy()
    seeded[1] = SEED
    rows = []
    for name, overrides in ABLATIONS:
        params = {**P, **overrides}
        burden = []
        for x0 in (model.INITIAL_STATE, seeded):
            X, t_ext = solve(params, x0)
            assert t_ext is None          # the ablation runs stay above the threshold
            burden.append(np.trapezoid(X[:, 1] + X[:, 3], TIME_GRID))
        rows.append((name, model.reproduction_number(params), *burden))
    return rows


def untreated():
    print("Untreated baseline (Sections 4.1 and 4.2)")
    long_tau = np.linspace(0.0, 1200.0, 120001)
    X, _ = solve(tau=long_tau)
    s, i = X[:, 0], X[:, 1]
    early = long_tau < 30.0
    print(f"  min s on [0, 1200] = {s.min():.1e}; first trough {s[early].min():.1e} "
          f"at tau = {long_tau[early][np.argmin(s[early])]:.1f}")
    t_peak, i_peak = peaks(long_tau, i)
    late = t_peak > 600.0
    print(f"  after tau = 600: peak spacing {np.diff(t_peak[late]).mean():.2f}, "
          f"peak heights differ by {np.ptp(i_peak[late]):.1e}")


def toxicity():
    print("\nToxicity scale 4 (Section 4.2)")
    base, _ = solve()
    X4, t_ext = solve(model.scaled_params(4.0))
    print(f"  s reaches the threshold at tau = {t_ext:.1f}; peak i {X4[:, 1].max():.3f} "
          f"(baseline {base[:, 1].max():.3f})")


def dosing():
    print("\nConstant dosing (Section 4.3)")
    _, t_ext = solve(u=1.25)
    print(f"  u = 1.25: s reaches the threshold at tau = {t_ext:.1f}")


def ablations():
    print("\nTable 6: mechanism ablations, B = int_0^200 (i + p)")
    rows = ablation_table()
    full = rows[0][3]
    for name, r0, b_unseeded, b_seeded in rows:
        print(f"  {name:20s} R0 = {r0:6.2f}  B(i0 = 0) = {b_unseeded:7.2f}  "
              f"B(i0 = 1e-6) = {b_seeded:7.2f}  ratio = {b_seeded / full:.2f}")


if __name__ == "__main__":
    untreated()
    toxicity()
    dosing()
    ablations()
