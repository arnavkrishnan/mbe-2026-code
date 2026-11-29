"""Closed-form threshold quantities at the baseline parameters: Sections 3.3,
3.4 (Table 4), 3.6 (Remark 3.11), 4.2 and 4.3.

    python thresholds.py
"""
import numpy as np
from scipy.optimize import brentq

import model

P = model.PARAMS


def main():
    r_p, r_c = model.route_numbers(P)
    r0 = r_p + r_c
    theta = model.uptake_fraction(P)
    r_p_free = r_p / (1.0 - theta)
    bound = model.pollutant_bound(P)
    print("Reproduction numbers (Sections 3.3 and 4.2)")
    print(f"  R_P = {r_p:.3f}, R_C = {r_c:.3f}, R_0 = {r0:.3f}; toxin share {100 * r_c / r0:.1f}%")
    print(f"  theta = {theta:.3f}; without uptake R_P^(0) = {r_p_free:.2f} "
          f"(factor {1 / (1 - theta):.0f}); bound b_P/(A eta) = {bound:.3f} "
          f"(R_P is {100 * (1 - r_p / bound):.1f}% below it)")
    print(f"  model without uptake (Remark 3.11): R_P^(0) + R_C = {r_p_free + r_c:.2f}")

    def capacity(f):
        return brentq(lambda k: f(*model.routes_vs_capacity(k)), 1e-6, 1.0)

    print(f"  as the carrying capacity is scaled by kappa: R_C = 1 at kappa = "
          f"{capacity(lambda rp, rpf, rc: rc - 1.0):.3f}, R_C = R_P at kappa = "
          f"{capacity(lambda rp, rpf, rc: rc - rp):.3f}")

    phi_c_rc = r_c * P["phi_c"]            # R_C is proportional to 1 / phi_C
    phi_c_r0 = brentq(lambda f: model.reproduction_number({**P, "phi_c": f}) - 1.0, 0.1, 100.0)
    print(f"  R_C < 1 needs phi_C > {phi_c_rc:.2f} (toxin half-life {np.log(2) / phi_c_rc:.2f}); "
          f"R_0 < 1 needs phi_C > {phi_c_r0:.1f}; baseline half-life {np.log(2) / P['phi_c']:.2f}")

    print("\nTable 4: normalized sensitivities of R_0 at baseline")
    for name, value in model.sensitivity_indices(P).items():
        print(f"  {name:14s} {value:+.4f}")

    print("\nConstant dose (Section 4.3)")
    u_crit = brentq(lambda u: model.reproduction_number(P, u) - 1.0, 0.0, 1.0 - P["phi"] - 1e-9)
    print(f"  R_u = 1 at u_crit = {u_crit:.3f}; no positive-biomass equilibrium for u >= {1 - P['phi']:.2f}")
    for u in (0.3125, 0.625):
        print(f"  u = {u:<6g} R_u = {model.reproduction_number(P, u):.2f}")


if __name__ == "__main__":
    main()
