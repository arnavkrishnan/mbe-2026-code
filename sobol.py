"""Global sensitivity analysis (Section 5.1, Figure 7): total-order Sobol
indices of the pollutant p and the toxin c at tau = 1, 2, ..., 40 for the
untreated model, with the eight dimensionless parameters varied by +/-25%
about baseline.

    python sobol.py        # 18,432 simulations in parallel; writes results/sobol.npz
"""
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from SALib.analyze import sobol
from SALib.sample import saltelli
from scipy.integrate import odeint

import model

DAYS = 40
POINTS_PER_DAY = 101
BASE_SAMPLES = 2**10
SPREAD = 0.25
OUTPUTS = {"P": 3, "C": 4}        # output name and state index
OUT = Path(__file__).resolve().parent / "results" / "sobol.npz"
PROBLEM = {
    "num_vars": len(model.PARAM_ORDER),
    "names": model.PARAM_ORDER,
    "bounds": [[(1 - SPREAD) * model.PARAMS[k], (1 + SPREAD) * model.PARAMS[k]]
               for k in model.PARAM_ORDER],
}


def daily_outputs(values):
    """p and c at tau = 1, ..., DAYS. Each unit interval is integrated with
    odeint (LSODA, default tolerances) from the state at the end of the last."""
    params = dict(zip(model.PARAM_ORDER, values))

    def rhs(y, t):
        return model.state_rhs(np.maximum(y, 0.0), 0.0, params)

    x = model.INITIAL_STATE
    out = np.empty((DAYS, len(OUTPUTS)))
    for day in range(DAYS):
        x = odeint(rhs, x, np.linspace(day, day + 1, POINTS_PER_DAY))[-1]
        out[day] = x[list(OUTPUTS.values())]
    return out


def main():
    # Saltelli's scheme as used in the paper. SALib recommends SALib.sample.sobol
    # instead, but that generator gives different samples, so the published
    # indices are reproduced with the original one.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        X = saltelli.sample(PROBLEM, BASE_SAMPLES)
    with ProcessPoolExecutor() as pool:
        Y = np.array(list(pool.map(daily_outputs, X, chunksize=64)))
    print(f"{len(X)} simulations")
    indices = {}
    for q, name in enumerate(OUTPUTS):
        ST = np.array([sobol.analyze(PROBLEM, Y[:, day, q])["ST"] for day in range(DAYS)])
        indices[f"Si_{name}"] = np.clip(ST, 0, 1)
        print(f"\nlargest total-order indices for {name.lower()}")
        for day in (1, 5, 10, 20, 30, 40):
            top = np.argsort(ST[day - 1])[::-1][:3]
            print(f"  tau = {day:2d}: " + ", ".join(
                f"{model.PARAM_ORDER[j]} {ST[day - 1, j]:.2f}" for j in top))
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, t=np.arange(1, DAYS + 1), **indices)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
