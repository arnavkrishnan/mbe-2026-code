# mbe-2026-code

Code for the paper *Bioaugmented remediation as an environmentally transmitted
infection: Threshold dynamics and dosing control* by Arnav Krishnan, Mohan
Parthasarathy and Padmanabhan Seshaiyer.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

| Script | Reproduces |
| --- | --- |
| `thresholds.py` | Reproduction numbers and sensitivity indices (Sections 3.3–3.6, 4.2–4.3; Table 4) |
| `symbolic_checks.py` | Symbolic check that R₀ = R_P + R_C (Proposition 3.5) |
| `equilibria.py` | Endemic equilibria and their stability (Sections 3.5, 4.2; Table 5) |
| `simulate.py` | Simulations, constant dosing and ablations (Section 4; Table 6) |
| `sobol.py` | Sobol sensitivity indices (Section 5.1) |
| `identifiability.py` | Practical identifiability (Section 5.2; Table 7) |
| `structural_identifiability.jl` | Structural identifiability (Section 5.2) |
| `control.py` | Optimal dosing (Section 6) |
| `figures.py` | Figures 2–9, written to `figures/` |

`model.py` defines the model and its baseline parameters (Table 3).

The slow computations are cached in `results/`, so `figures.py` runs in under a
minute. To recompute them:

```sh
python sobol.py                    # results/sobol.npz
python identifiability.py --fit    # results/identifiability.csv (about 5 min)
python control.py --robustness     # results/weight_sweep.json (about 5 min)
```

The structural identifiability check uses Julia:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. structural_identifiability.jl
```

## Citation

Please cite the paper (see `CITATION.cff`). This code is archived on Zenodo at
[10.5281/zenodo.24664795](https://doi.org/10.5281/zenodo.24664795).

## License

MIT
