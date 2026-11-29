"""Shared plot style for the manuscript figures (figures.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

FULL = 6.3
NARROW = 4.4
DPI = 300

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.title_fontsize": 8,
    "axes.linewidth": 0.5,
    "axes.edgecolor": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "grid.color": "black",
    "grid.alpha": 0.35,
    "axes.axisbelow": True,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "black",
    "legend.borderpad": 0.4,
    "legend.handlelength": 2.0,
    "legend.labelspacing": 0.3,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "figure.constrained_layout.use": True,
    "savefig.dpi": DPI,
    "pdf.fonttype": 42,
})

STATE = {"s": "#1F4E79", "i": "#A23B2A", "rho": "#2E6B3F",
         "p": "#B07A1A", "c": "#8E3B6E"}
STATE_ORDER = ["s", "i", "rho", "p", "c"]
STATE_TEX = {"s": "$s$", "i": "$i$", "rho": r"$\varrho$", "p": "$p$",
             "c": "$c$"}
TEAL = "#2A7F7F"
BROWN = "#7A5230"
LIGHT = "#8FA9C8"
TIME = r"Time $\tau$"


def sweep_colors(n):
    ramp = LinearSegmentedColormap.from_list(
        "navy", ["#A9C3DF", "#3D6FA3", "#1F4E79", "#0B1A2E"])
    return ramp(np.linspace(0.0, 1.0, n))


def reference_line(ax, y=None, x=None):
    kw = dict(color="black", lw=0.6, ls="--", zorder=1.5)
    if y is not None:
        ax.axhline(y, **kw)
    if x is not None:
        ax.axvline(x, **kw)


def legend(ax, *args, **kwargs):
    leg = ax.legend(*args, **kwargs)
    leg.get_frame().set_linewidth(0.5)
    return leg


def panel(ax, xlabel, k):
    ax.set_xlabel(f"{xlabel}\n" + rf"$\mathbf{{({'abcdefgh'[k]})}}$",
                  linespacing=1.7)


def finish(ax, xgrid=True):
    ax.minorticks_off()
    if not xgrid:
        ax.grid(False, axis="x")


def save(fig, path):
    """Save an RGB PNG at DPI and a vector PDF. The PNG is drawn first: the PDF
    pass can shift the constrained layout of figure-level legends (Figure 7)."""
    png = path.with_suffix(".png")
    fig.savefig(png, dpi=DPI)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    Image.open(png).convert("RGB").save(png, dpi=(DPI, DPI))   # AIMS asks for RGB figures
    print("wrote", path.name + ".pdf/.png")
