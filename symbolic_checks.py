"""Symbolic check (SymPy) of the next-generation computation of R_0 on the
dimensional model (2.2): the spectral radius of F V^{-1} is R_P + R_C
(Proposition 3.5).

    python symbolic_checks.py
"""
import sympy as sp

r, K, d, g, mu, dP, dC, al, yC, eta, bP, bC = sp.symbols(
    "r K delta gamma mu delta_P delta_C alpha y_C eta beta_P beta_C", positive=True)
S, I, R, P, C = sp.symbols("S I R P C")
A = g + mu + d
S0 = K * (r - d) / r
E1 = {S: S0, I: 0, R: 0, P: 0, C: 0}
R_P = al * bP * S0 / (A * (eta * S0 + dP))
R_C = yC * mu * bC * S0 / (A * dC)


def main():
    y = sp.Matrix([I, P, C])
    new = sp.Matrix([(bP * P + bC * C) * S, 0, 0])
    other = sp.Matrix([A * I, (eta * (S + R) + dP) * P - al * I, dC * C - yC * mu * I])
    F = new.jacobian(y).subs(E1)
    V = other.jacobian(y).subs(E1)
    nonzero = [e for e in (F * V.inv()).eigenvals() if sp.simplify(e) != 0]
    print("R_0 = R_P + R_C (Proposition 3.5):",
          len(nonzero) == 1 and sp.simplify(nonzero[0] - (R_P + R_C)) == 0)


if __name__ == "__main__":
    main()
