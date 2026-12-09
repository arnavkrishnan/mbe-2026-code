"""Dimensionless model, its reproduction numbers, sensitivity indices and costate
equations.

Imported by the other scripts.
"""
import numpy as np

PARAMS = {
    "phi": 0.05,
    "gamma": 0.10,
    "mu": 0.40,
    "phi_p": 0.02,
    "phi_c": 0.10,
    "b_p": 0.50,
    "b_c": 1.50,
    "eta": 1.20,
}
PARAM_ORDER = list(PARAMS)
INITIAL_STATE = np.array([0.2, 0.0, 0.0, 1.0, 0.0])


def scaled_params(toxicity_scale, params=PARAMS):
    return {**params, "b_p": params["b_p"] * toxicity_scale,
            "b_c": params["b_c"] * toxicity_scale}


def exit_rate(params):
    return params["gamma"] + params["mu"] + params["phi"]


def state_rhs(x, u, params):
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
    phi = params["phi"]
    if u >= 1.0 - phi:
        return 0.0, 0.0
    s0 = phi * (1.0 - phi - u) / (phi + u)
    return s0, u * s0 / phi


def route_numbers(params, u=0.0):
    s0, rho0 = disease_free_state(params, u)
    A = exit_rate(params)
    r_p = s0 * params["b_p"] / (A * (params["eta"] * (s0 + rho0) + params["phi_p"]))
    r_c = s0 * params["b_c"] / (A * params["phi_c"])
    return r_p, r_c


def reproduction_number(params, u=0.0):
    return sum(route_numbers(params, u))


def uptake_fraction(params):
    s0 = 1.0 - params["phi"]
    return params["eta"] * s0 / (params["eta"] * s0 + params["phi_p"])


def pollutant_bound(params):
    return params["b_p"] / (exit_rate(params) * params["eta"])


def routes_vs_capacity(kappa, params=PARAMS):
    s0 = 1.0 - params["phi"]
    A = exit_rate(params)
    r_p = kappa * params["b_p"] * s0 / (A * (kappa * params["eta"] * s0 + params["phi_p"]))
    r_p_free = kappa * params["b_p"] * s0 / (A * params["phi_p"])
    r_c = kappa * params["b_c"] * s0 / (A * params["phi_c"])
    return r_p, r_p_free, r_c


def sensitivity_indices(params):
    r_p, r_c = route_numbers(params)
    r0 = r_p + r_c
    A = exit_rate(params)
    theta = uptake_fraction(params)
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
    return X[:, 0] * (Psi[:, 0] - Psi[:, 2]) / weights[3]
