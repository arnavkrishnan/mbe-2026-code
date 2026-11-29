"""Dimensionless bioaugmentation model (Section 2.3), its reproduction numbers
(Sections 3.2, 3.3 and 3.7), sensitivity indices (Section 3.4) and the
costate equations of the optimal dosing problem (Section 6.1).

State vector x = (s, i, rho, p, c): susceptible, intoxicated and resistant
biomass, pollutant-equivalent concentration and toxin concentration.
"""
import numpy as np

# Baseline dimensionless parameters (Table 3).
PARAMS = {
    "phi": 0.05,     # baseline cell death
    "gamma": 0.10,   # repair, I -> R
    "mu": 0.40,      # lysis of intoxicated cells
    "phi_p": 0.02,   # abiotic pollutant decay
    "phi_c": 0.10,   # abiotic toxin decay
    "b_p": 0.50,     # pollutant toxicity coupling
    "b_c": 1.50,     # toxin toxicity coupling
    "eta": 1.20,     # biological degradation
}
PARAM_ORDER = list(PARAMS)
INITIAL_STATE = np.array([0.2, 0.0, 0.0, 1.0, 0.0])


def scaled_params(toxicity_scale, params=PARAMS):
    """Multiply b_P and b_C by a common factor (equivalent to scaling beta_0)."""
    return {**params, "b_p": params["b_p"] * toxicity_scale,
            "b_c": params["b_c"] * toxicity_scale}


def exit_rate(params):
    """A = gamma + mu + phi, the rate of leaving the intoxicated class."""
    return params["gamma"] + params["mu"] + params["phi"]


def state_rhs(x, u, params):
    """Right-hand side of the dimensionless model (2.5) with dose u."""
    s, i, rho, p, c = x
    exposure = params["b_p"] * p + params["b_c"] * c
    return np.array([
        s * (1.0 - (s + i + rho)) - exposure * s - params["phi"] * s - u * s,
        exposure * s - exit_rate(params) * i,
        params["gamma"] * i + u * s - params["phi"] * rho,
        i - params["eta"] * (s + rho) * p - params["phi_p"] * p,
        i - params["phi_c"] * c,
    ])


def disease_free_state(params, u=0.0):
    """Susceptible and resistant biomass (s0, rho0) of the disease-free
    equilibrium under a constant dose u (Section 4.3); zero for u >= 1 - phi."""
    phi = params["phi"]
    if u >= 1.0 - phi:
        return 0.0, 0.0
    s0 = phi * (1.0 - phi - u) / (phi + u)
    return s0, u * s0 / phi


def route_numbers(params, u=0.0):
    """Pollutant and toxin contributions (R_P, R_C) to the controlled
    reproduction number R_u of (4.2); u = 0 gives R_0 = R_P + R_C."""
    s0, rho0 = disease_free_state(params, u)
    A = exit_rate(params)
    r_p = s0 * params["b_p"] / (A * (params["eta"] * (s0 + rho0) + params["phi_p"]))
    r_c = s0 * params["b_c"] / (A * params["phi_c"])
    return r_p, r_c


def reproduction_number(params, u=0.0):
    """R_0 (u = 0) or the controlled reproduction number R_u."""
    return sum(route_numbers(params, u))


def uptake_fraction(params):
    """theta of (3.8): share of pollutant removal at E_1 due to the degraders."""
    s0 = 1.0 - params["phi"]
    return params["eta"] * s0 / (params["eta"] * s0 + params["phi_p"])


def pollutant_bound(params):
    """Bound b_P / (A eta) on R_P for every carrying capacity (Proposition 3.6)."""
    return params["b_p"] / (exit_rate(params) * params["eta"])


def routes_vs_capacity(kappa, params=PARAMS):
    """R_P, R_P without uptake, and R_C when the carrying capacity is scaled by
    kappa with all dimensional rates fixed (Figure 2)."""
    s0 = 1.0 - params["phi"]
    A = exit_rate(params)
    r_p = kappa * params["b_p"] * s0 / (A * (kappa * params["eta"] * s0 + params["phi_p"]))
    r_p_free = kappa * params["b_p"] * s0 / (A * params["phi_p"])
    r_c = kappa * params["b_c"] * s0 / (A * params["phi_c"])
    return r_p, r_p_free, r_c


def sensitivity_indices(params):
    """Normalized forward sensitivity indices of R_0 with respect to the
    dimensional parameters (Table 4), evaluated from dimensionless values."""
    r_p, r_c = route_numbers(params)
    r0 = r_p + r_c
    A = exit_rate(params)
    theta = uptake_fraction(params)
    # r - delta and delta enter through phi = delta / r: delta / (r - delta) = phi / (1 - phi)
    ratio = params["phi"] / (1.0 - params["phi"])
    k = (1.0 - theta) * r_p / r0 + r_c / r0
    return {
        "alpha, beta_P": r_p / r0,
        "y_C, beta_C": r_c / r0,
        "delta_C": -r_c / r0,
        "gamma": -params["gamma"] / A,
        "mu": r_c / r0 - params["mu"] / A,
        "eta": -theta * r_p / r0,
        "delta_P": -(1.0 - theta) * r_p / r0,
        "K": k,
        "r": k * ratio,
        "delta": -k * ratio - params["phi"] / A,
    }


def costate_rhs(x, psi, u, params, weights):
    """Costate equations (6.3): d psi / d tau = -dH/dx with H = L + psi . f."""
    s, i, rho, p, c = x
    ps, pi, pr, pp, pc = psi
    exposure = params["b_p"] * p + params["b_c"] * c
    A = exit_rate(params)
    eta = params["eta"]
    dH_ds = (ps * (1.0 - (s + i + rho) - s - exposure - params["phi"] - u)
             + pi * exposure + pr * u - pp * eta * p)
    dH_di = weights[0] - ps * s - pi * A + pr * params["gamma"] + pp + pc
    dH_drho = -ps * s - pr * params["phi"] - pp * eta * p
    dH_dp = (weights[1] - ps * params["b_p"] * s + pi * params["b_p"] * s
             - pp * (eta * (s + rho) + params["phi_p"]))
    dH_dc = weights[2] + (pi - ps) * params["b_c"] * s - pc * params["phi_c"]
    return -np.array([dH_ds, dH_di, dH_drho, dH_dp, dH_dc])


def unconstrained_control(X, Psi, weights):
    """Minimizer of H in u before the box constraint, s (psi_s - psi_rho) / a_4 (6.4)."""
    return X[:, 0] * (Psi[:, 0] - Psi[:, 2]) / weights[3]
