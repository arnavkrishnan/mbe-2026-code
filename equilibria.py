"""Endemic equilibria from G(lambda) = 1 and the eigenvalues of the Jacobian
there (Sections 3.5 and 4.2, Table 5, Figure 5).

    python equilibria.py
"""
import numpy as np
from scipy.optimize import brentq

import model

P = model.PARAMS
LAMBDA_MAX = 1.0 - P["phi"]       # the exposure rate lambda lies in (0, 1 - phi)


def susceptible(lam, params=P):
    """s(lambda) of (3.14) in dimensionless form."""
    A = model.exit_rate(params)
    return (1.0 - params["phi"] - lam) / (1.0 + lam * (params["phi"] + params["gamma"]) / (A * params["phi"]))


def closure(toxicity_scale, params=P):
    """The function G of (3.15); G(0) = R_0 and endemic equilibria solve G = 1."""
    p = model.scaled_params(toxicity_scale, params)
    A = model.exit_rate(p)

    def G(lam):
        s = susceptible(lam, p)
        rho = p["gamma"] * lam * s / (A * p["phi"])
        return s / A * (p["b_p"] / (p["eta"] * (s + rho) + p["phi_p"]) + p["b_c"] / p["phi_c"])

    return G


def exposure_root(toxicity_scale):
    """lambda* with G(lambda*) = 1, or NaN when R_0 <= 1 (Theorem 3.7)."""
    G = closure(toxicity_scale)
    if G(0.0) <= 1.0:
        return np.nan
    return brentq(lambda lam: G(lam) - 1.0, 1e-12, LAMBDA_MAX - 1e-9)


def endemic_state(toxicity_scale):
    """lambda* and the endemic equilibrium (s, i, rho, p, c)."""
    p = model.scaled_params(toxicity_scale)
    A = model.exit_rate(p)
    lam = exposure_root(toxicity_scale)
    s = susceptible(lam, p)
    rho = p["gamma"] * lam * s / (A * p["phi"])
    i = lam * s / A
    return lam, np.array([s, i, rho, i / (p["eta"] * (s + rho) + p["phi_p"]), i / p["phi_c"]])


def jacobian(x, params, h=1e-7):
    """Central-difference Jacobian of the uncontrolled model at x."""
    J = np.empty((5, 5))
    for k in range(5):
        e = np.zeros(5)
        e[k] = h
        J[:, k] = (model.state_rhs(x + e, 0.0, params) - model.state_rhs(x - e, 0.0, params)) / (2 * h)
    return J


if __name__ == "__main__":
    print("Table 5: endemic equilibria from G(lambda) = 1")
    print(f"{'scale':>6} {'R0':>6} {'lambda*':>8} {'s*':>7} {'i*':>7} {'rho*':>7} "
          f"{'p*':>7} {'c*':>7} {'max Re(nu)':>11}")
    for scale in (0.25, 1.0):
        lam, x = endemic_state(scale)
        nu = np.linalg.eigvals(jacobian(x, model.scaled_params(scale)))
        print(f"{scale:>6g} {closure(scale)(0.0):>6.2f} {lam:>8.4f} "
              + " ".join(f"{v:>7.4f}" for v in x) + f" {nu.real.max():>+11.4f}")
    print(f"{0.03:>6g} {closure(0.03)(0.0):>6.2f}  R_0 < 1, no endemic equilibrium (Theorem 3.7)")
