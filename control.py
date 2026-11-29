"""Dosing control (Section 6): the forward-backward sweep for the optimality
system (6.3)-(6.4), comparison with the best constant dose (Section 6.2) and
the robustness sweep over a_4 and u_max (Figure 9).

    python control.py                 # Section 6.2; Figure 9 from results/weight_sweep.json
    python control.py --robustness    # also recompute results/weight_sweep.json (about 5 min)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import model

P = model.PARAMS
TIME_GRID = np.linspace(0.0, 40.0, 801)       # tau_f = 40, 801 nodes
A4, UMAX = 0.5, 1.0                           # baseline dose weight and cap (Table 3)
RELAX = (0.2, 0.05)                           # update weights, the second used if the first fails
TOL = 1e-6
A4_VALUES = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16]
CAP_VALUES = [0.2, 0.4, 0.6, 0.8, 1, 1.5, 2, 3, 4]
CACHE = Path(__file__).resolve().parent / "results" / "weight_sweep.json"


def weights(a4):
    """(a_1, a_2, a_3, a_4) of the objective (6.2)."""
    return (1.0, 1.0, 1.0, float(a4))


def rk4_forward(u, tau=TIME_GRID):
    """Classical RK4 for the states; u is given on the nodes of tau."""
    X = np.zeros((tau.size, 5))
    X[0] = model.INITIAL_STATE
    f = model.state_rhs
    for k in range(tau.size - 1):
        h, xk = tau[k + 1] - tau[k], X[k]
        um = 0.5 * (u[k] + u[k + 1])
        k1 = f(xk, u[k], P)
        k2 = f(xk + 0.5 * h * k1, um, P)
        k3 = f(xk + 0.5 * h * k2, um, P)
        k4 = f(xk + h * k3, u[k + 1], P)
        X[k + 1] = xk + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


def rk4_backward(X, u, w, tau=TIME_GRID):
    """Classical RK4 for the costates, backward from psi(tau_f) = 0."""
    def g(x, psi, uk):
        return model.costate_rhs(x, psi, uk, P, w)

    Psi = np.zeros((tau.size, 5))
    for k in range(tau.size - 1, 0, -1):
        h, pk = tau[k] - tau[k - 1], Psi[k]
        um, xm = 0.5 * (u[k] + u[k - 1]), 0.5 * (X[k] + X[k - 1])
        m1 = g(X[k], pk, u[k])
        m2 = g(xm, pk - 0.5 * h * m1, um)
        m3 = g(xm, pk - 0.5 * h * m2, um)
        m4 = g(X[k - 1], pk - h * m3, u[k - 1])
        Psi[k - 1] = pk - h / 6.0 * (m1 + 2 * m2 + 2 * m3 + m4)
    return Psi


def objective(X, u, w, tau=TIME_GRID):
    """The objective (6.2), by the trapezoidal rule."""
    return np.trapezoid(w[0] * X[:, 1] + w[1] * X[:, 3] + w[2] * X[:, 4] + 0.5 * w[3] * u**2, tau)


def sweep(a4=A4, umax=UMAX, itmax=2000):
    """Forward-backward sweep from u = 0. Each update takes a convex combination
    with weight `relax` on the control from (6.4); if the sweep does not reach
    the tolerance, it is repeated with the next weight in RELAX."""
    w = weights(a4)
    for relax in RELAX:
        u = np.zeros_like(TIME_GRID)
        for it in range(1, itmax + 1):
            X = rk4_forward(u)
            Psi = rk4_backward(X, u, w)
            u_new = relax * np.clip(model.unconstrained_control(X, Psi, w), 0.0, umax) + (1 - relax) * u
            change = np.linalg.norm(u_new - u) / (np.linalg.norm(u_new) + 1e-12)
            u = u_new
            if change < TOL:
                break
        if change < TOL:
            break
    X = rk4_forward(u)
    return {"u": u, "X": X, "J": objective(X, u, w), "iterations": it,
            "relax": relax, "change": change}


def constant_objective(c, a4=A4):
    u = np.full_like(TIME_GRID, c)
    return objective(rk4_forward(u), u, weights(a4))


def best_constant(a4=A4, umax=UMAX):
    """Best constant dose on [0, u_max] and its objective."""
    res = minimize_scalar(constant_objective, bounds=(0.0, umax), args=(a4,),
                          method="bounded", options={"xatol": 1e-6})
    candidates = [(res.x, res.fun), (umax, constant_objective(umax, a4)),
                  (0.0, constant_objective(0.0, a4))]
    return min(candidates, key=lambda t: t[1])


def compare(a4, umax):
    """Reduction (%) of the computed schedule relative to the best constant dose."""
    res = sweep(a4, umax)
    u_c, J_c = best_constant(a4, umax)
    return {"a4": a4, "umax": umax, "J": res["J"], "iters": res["iterations"],
            "relax": res["relax"], "err": res["change"], "u_c": float(u_c),
            "J_c": float(J_c), "gain": 100 * (J_c - res["J"]) / J_c}


def robustness():
    """Figure 9: the comparison for each a_4 (u_max = 1) and each u_max (a_4 = 0.5)."""
    results = {"baseline": compare(A4, UMAX),
               "by_a4": [compare(a4, UMAX) for a4 in A4_VALUES],
               "by_cap": [compare(A4, cap) for cap in CAP_VALUES]}
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(results, indent=1))
    return results


def schedule_summary():
    print("Computed schedule (Section 6.2)")
    res = sweep()
    u_c, J_c = best_constant()
    print(f"  converged in {res['iterations']} iterations (update weight {res['relax']}, "
          f"relative change {res['change']:.2e})")
    print(f"  J: schedule {res['J']:.2f}, no dose {constant_objective(0.0):.2f}, "
          f"maximum dose {constant_objective(UMAX):.2f}")
    print(f"  best constant dose {u_c:.3f} with J = {J_c:.2f}; reduction {100 * (J_c - res['J']) / J_c:.1f}%")


if __name__ == "__main__":
    schedule_summary()
    if "--robustness" in sys.argv:
        results = robustness()
    else:
        results = json.loads(CACHE.read_text())
    print("\nFigure 9 (cached in results/weight_sweep.json unless --robustness):")
    for key, label in (("by_a4", "a4"), ("by_cap", "umax")):
        for r in results[key]:
            print(f"  {label} = {r[label]:<5g} best constant {r['u_c']:.3f}  reduction {r['gain']:5.1f}%  "
                  f"(update weight {r['relax']}, relative change {r['err']:.2e})")
