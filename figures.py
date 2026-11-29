"""Draw Figures 2-9 of the manuscript into ./figures (vector PDF and 300-dpi PNG).
Figure 1 is a diagram drawn in the LaTeX source.

    python figures.py                       # all figures (under a minute)
    python figures.py coupling sobol ...    # selected figures

Figure 7 reads results/sobol.npz (sobol.py) and Figure 9 reads
results/weight_sweep.json (control.py --robustness); the others are computed here.
"""
import json
import sys
from pathlib import Path

import numpy as np

import figstyle as fs
import matplotlib.pyplot as plt

import control
import equilibria
import model
import simulate

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
RESULTS = HERE / "results"
P = model.PARAMS


def coupling():
    """Figure 2: route contributions as the carrying capacity is scaled by kappa."""
    kappa = np.logspace(-3, 1, 400)
    r_p, r_p_free, r_c = model.routes_vs_capacity(kappa)
    bound = model.pollutant_bound(P)
    fig, ax = plt.subplots(figsize=(fs.NARROW, 3.0))
    ax.loglog(kappa, r_c, color=fs.STATE["c"], label=r"Toxin route $\mathcal{R}_C$")
    ax.loglog(kappa, r_p, color=fs.STATE["p"], label=r"Pollutant route $\mathcal{R}_P$")
    ax.loglog(kappa, r_p_free, color=fs.STATE["p"], ls="--",
              label=r"Pollutant route without uptake ($\eta=0$)")
    ax.axhline(bound, color=fs.STATE["p"], lw=0.8, ls="-.",
               label=rf"Bound $\alpha\beta_P/(A\eta)={bound:.3f}$")
    fs.reference_line(ax, y=1.0, x=1.0)
    ax.text(8.5, 1.35, "Threshold 1", ha="right")
    ax.text(1.15, 1.5e-3, "Baseline", rotation=90, va="bottom")
    ax.set(xlabel=r"Carrying-capacity scale $\kappa$", ylabel="Route reproduction number",
           xlim=(1e-3, 10), ylim=(1e-3, 1e3))
    fs.legend(ax, loc="upper left")
    fs.finish(ax)
    fs.save(fig, OUT / "route_coupling")


def baseline():
    """Figure 3: untreated baseline trajectory and intoxicated biomass."""
    tau = simulate.TIME_GRID
    X, _ = simulate.solve()
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL, 2.7))
    ax = axes[0]
    for j, key in enumerate(fs.STATE_ORDER):
        ax.plot(tau, X[:, j], color=fs.STATE[key], label=fs.STATE_TEX[key])
    ax.set(ylabel="Dimensionless state", xlim=(0, tau[-1]), ylim=(0, 1.45))
    fs.panel(ax, fs.TIME, 0)
    fs.legend(ax, loc="upper center", ncol=5, columnspacing=1.0, handlelength=1.5)
    fs.finish(ax)
    ax = axes[1]
    i = X[:, 1]
    k = int(np.argmax(i))
    ax.plot(tau, i, color=fs.STATE["i"])
    ax.plot(tau[k], i[k], "o", color=fs.STATE["i"])
    ax.text(0.04, 0.94, rf"Peak $i_{{\mathrm{{max}}}}={i[k]:.3f}$ at $\tau={tau[k]:.1f}$",
            transform=ax.transAxes, va="top")
    ax.set(ylabel=r"Intoxicated biomass $i$", xlim=(0, tau[-1]), ylim=(0, 1.2 * i[k]))
    fs.panel(ax, fs.TIME, 1)
    fs.finish(ax)
    fs.save(fig, OUT / "baseline")


def summarize(X):
    """Peak and mean of i and the terminal states of a run on [0, 200] (Figures 4 and 6)."""
    i = X[:, 1]
    return {"peak_i": i.max(), "mean_i": np.trapezoid(i, simulate.TIME_GRID) / simulate.TAU_FINAL,
            "final_s": X[-1, 0], "final_r": X[-1, 2], "final_p": X[-1, 3], "final_c": X[-1, 4]}


def sweep_figure(vals, Xs, labels, legend_title, xlabel, name, log_states, log_x):
    """Figures 4 and 6: runs in (a, b), peak and mean of i in (c), terminal values in (d)."""
    tau = simulate.TIME_GRID
    colors = fs.sweep_colors(len(vals))
    floor = 1e-4
    fig, axes = plt.subplots(2, 2, figsize=(fs.FULL, 5.0))
    for q, (j, ylabel) in enumerate(((1, r"Intoxicated biomass $i$"), (3, r"Pollutant $p$"))):
        ax = axes[0, q]
        for X, lab, col in zip(Xs, labels, colors):
            ax.plot(tau, np.maximum(X[:, j], floor) if log_states else X[:, j], color=col, label=lab)
            if j == 1:
                m = int(np.argmax(X[:, 1]))
                ax.plot(tau[m], X[m, 1], "o", color=col)
        if log_states:
            ax.set(yscale="log", ylim=(floor, None))
        ax.set(ylabel=ylabel, xlim=(0, tau[-1]))
        fs.panel(ax, fs.TIME, q)
        fs.finish(ax)
    leg = fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
                     ncol=len(vals), title=legend_title)
    leg.get_frame().set_linewidth(0.5)

    rows = [summarize(X) for X in Xs]
    col = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    ax = axes[1, 0]
    ax.plot(vals, col["peak_i"], "o-", color=fs.STATE["i"], label=r"Peak $i_{\mathrm{max}}$")
    ax.plot(vals, col["mean_i"], "s--", color=fs.STATE["i"], mfc="white", label=r"Mean $\bar{i}$")
    ax.set(ylabel=r"Intoxicated biomass $i$", ylim=(0, 1.3 * max(col["peak_i"])))
    fs.panel(ax, xlabel, 2)
    fs.legend(ax, loc="upper right")

    ax = axes[1, 1]
    if log_x:
        r0 = [model.reproduction_number(model.scaled_params(b)) for b in vals]
        ax.plot(vals, r0, "o-", color=fs.TEAL, label=r"$\mathcal{R}_0$")
        for key in ("p", "c"):
            ax.plot(vals, np.maximum(col[f"final_{key}"], 1e-10), "o-",
                    color=fs.STATE[key], label=rf"Final ${key}(\tau_f)$")
        fs.reference_line(ax, y=1.0)
        ax.set(yscale="log", ylabel="Value")
    else:
        for key, field, tex in (("s", "final_s", "s"), ("rho", "final_r", r"\varrho"),
                                ("p", "final_p", "p"), ("c", "final_c", "c")):
            ax.plot(vals, col[field], "o-", color=fs.STATE[key], label=rf"Final ${tex}(\tau_f)$")
        ax.set(ylabel="Dimensionless state", ylim=(0, None))
    fs.panel(ax, xlabel, 3)
    fs.legend(ax, loc="best")

    for ax in axes[1]:
        if log_x:
            ax.set_xscale("log")
            ax.set_xticks(vals, labels)
            ax.set_xlim(vals[0] / 1.3, vals[-1] * 1.3)
        else:
            ax.set_xlim(vals[0] - 0.05, vals[-1] + 0.05)
        fs.finish(ax)
    fs.save(fig, OUT / name)


def sweeps():
    """Figure 4 (toxicity scale) and Figure 6 (constant dose)."""
    vals = np.array(simulate.TOXICITY_SCALES)
    Xs = [simulate.solve(model.scaled_params(k))[0] for k in vals]
    sweep_figure(vals, Xs, [rf"$\times{k:g}$" for k in vals], "Toxicity scale",
                 "Toxicity scale", "beta_sweep", log_states=False, log_x=True)
    vals = simulate.DOSES
    Xs = [simulate.solve(u=u)[0] for u in vals]
    sweep_figure(vals, Xs, [f"{u:.2f}" for u in vals], "Dose $u$",
                 r"Constant dose $u$", "dose_sweep", log_states=True, log_x=False)


def gclosure():
    """Figure 5: G(lambda) at three toxicity scales."""
    L = equilibria.LAMBDA_MAX
    lam = np.linspace(0.0, L - 1e-6, 2000)
    fig, ax = plt.subplots(figsize=(fs.NARROW, 3.0))
    for scale, col in zip((0.03, 0.25, 1.0), fs.sweep_colors(3)):
        G = equilibria.closure(scale)
        root = equilibria.exposure_root(scale)
        label = rf"$\times{scale:g}$: $\mathcal{{R}}_0={G(0.0):.2f}$"
        if np.isfinite(root):
            label += rf", $\lambda^*={root:.3f}$"
            ax.vlines(root, 2e-2, 1.0, color=col, ls=":", lw=0.8)
            ax.plot(root, 1.0, "*", ms=8, color=col, mec="black", mew=0.4, zorder=6)
        ax.plot(lam, [G(l) for l in lam], color=col, label=label)
        ax.plot(0.0, G(0.0), "o", color=col, clip_on=False, zorder=5)
    fs.reference_line(ax, y=1.0)
    ax.text(0.012, 1.3, "$G=1$")
    ax.set(yscale="log", xlim=(0, L), ylim=(2e-2, 60),
           xlabel=r"Exposure rate $\lambda$", ylabel=r"$G(\lambda)$")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, L], ["0", "0.2", "0.4", "0.6", "0.8", r"$1-\phi$"])
    handles, labels = ax.get_legend_handles_labels()
    fs.legend(ax, handles[::-1], labels[::-1], loc="upper right", title="Toxicity scale")
    fs.finish(ax)
    fs.save(fig, OUT / "G_closure")


def sobol():
    """Figure 7: total-order Sobol indices of p and c over time, from results/sobol.npz."""
    D = np.load(RESULTS / "sobol.npz")
    t = D["t"]
    symbols = [r"$\phi$", r"$\bar\gamma$", r"$\bar\mu$", r"$\phi_P$",
               r"$\phi_C$", r"$b_P$", r"$b_C$", r"$\bar\eta$"]
    colors = [fs.TEAL, fs.STATE["p"], fs.STATE["rho"], fs.LIGHT,
              fs.STATE["s"], fs.STATE["i"], fs.STATE["c"], fs.BROWN]
    styles = ["-", "--", "-", "--", "-", "-", "--", "--"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL, 3.0), sharey=True)
    for q, (key, ylabel) in enumerate((("Si_P", r"Total-order index for $p$"),
                                       ("Si_C", r"Total-order index for $c$"))):
        ax = axes[q]
        for j, lab in enumerate(symbols):
            ax.plot(t, D[key][:, j], color=colors[j], ls=styles[j], label=lab)
        ax.set(ylabel=ylabel, xlim=(t[0], t[-1]), ylim=(-0.02, 1.02))
        ax.yaxis.set_tick_params(labelleft=True)
        fs.panel(ax, fs.TIME, q)
        fs.finish(ax)
    leg = fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=8)
    leg.get_frame().set_linewidth(0.5)
    fs.save(fig, OUT / "sobol_total_order")


def dosing():
    """Figure 8: the computed schedule, objectives, states and running cost."""
    tau, umax, w = control.TIME_GRID, control.UMAX, control.weights(control.A4)
    res = control.sweep()
    X, u = res["X"], res["u"]
    costs = [control.constant_objective(0.0), control.constant_objective(umax), res["J"]]
    state_part = w[0] * X[:, 1] + w[1] * X[:, 3] + w[2] * X[:, 4]
    effort = 0.5 * w[3] * u**2
    fig, axes = plt.subplots(2, 2, figsize=(fs.FULL, 5.0))

    ax = axes[0, 0]
    ax.plot(tau, u, color=fs.TEAL)
    fs.reference_line(ax, y=umax)
    ax.set(ylabel=r"Dose $u^*$", xlim=(0, tau[-1]), ylim=(-0.04, 1.12 * umax))
    fs.panel(ax, fs.TIME, 0)
    fs.finish(ax)

    ax = axes[0, 1]
    bars = ax.bar(["No dose", "Maximum dose", "Computed"], costs, width=0.6,
                  edgecolor="black", linewidth=0.4, color=[fs.STATE["i"], fs.LIGHT, fs.TEAL])
    for bar, value in zip(bars, costs):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom")
    ax.set(ylabel=r"Objective $\widehat{J}$", ylim=(0, 1.15 * max(costs)))
    fs.panel(ax, "", 1)
    fs.finish(ax, xgrid=False)

    ax = axes[1, 0]
    for j, key in enumerate(fs.STATE_ORDER):
        ax.plot(tau, X[:, j], color=fs.STATE[key], label=fs.STATE_TEX[key])
    ax.set(ylabel="Dimensionless state", xlim=(0, tau[-1]))
    fs.panel(ax, fs.TIME, 2)
    fs.legend(ax, loc="upper right")
    fs.finish(ax)

    ax = axes[1, 1]
    total = state_part + effort
    ax.fill_between(tau, 0.0, total, color="#D9EAEA", lw=0)
    ax.plot(tau, total, color=fs.TEAL, label=rf"$L$ (area $\widehat{{J}}={costs[-1]:.2f}$)")
    ax.plot(tau, state_part, color=fs.STATE["i"], label=r"$a_1i+a_2p+a_3c$")
    ax.plot(tau, effort, color=fs.BROWN, ls="--", label=r"Effort $a_4u^2/2$")
    ax.set(ylabel=r"Running cost $L$", xlim=(0, tau[-1]), ylim=(0, None))
    fs.panel(ax, fs.TIME, 3)
    fs.legend(ax, loc="upper right")
    fs.finish(ax)
    fs.save(fig, OUT / "baseline_2x2")


def robustness():
    """Figure 9: reduction relative to the best constant dose, from results/weight_sweep.json."""
    results = json.loads((RESULTS / "weight_sweep.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL, 2.7), sharey=True)
    panels = ((results["by_a4"], "a4", r"Dose weight $a_4$ ($u_{\mathrm{max}}=1$)", control.A4),
              (results["by_cap"], "umax", r"Dosing cap $u_{\mathrm{max}}$ ($a_4=0.5$)", control.UMAX))
    for q, (rows, key, label, base) in enumerate(panels):
        ax = axes[q]
        x = [r[key] for r in rows]
        ax.plot(x, [r["gain"] for r in rows], "o-", color=fs.TEAL)
        fs.reference_line(ax, x=base)
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.set_xlim(x[0] / 1.25, x[-1] * 1.25)
        ax.yaxis.set_tick_params(labelleft=True)
        fs.panel(ax, label, q)
        fs.finish(ax)
    axes[0].set(ylabel=r"Reduction in $\widehat{J}$ (%)", ylim=(0, None))
    fs.save(fig, OUT / "weight_sweep")


FIGURES = {"coupling": coupling, "baseline": baseline, "sweeps": sweeps, "gclosure": gclosure,
           "sobol": sobol, "dosing": dosing, "robustness": robustness}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
