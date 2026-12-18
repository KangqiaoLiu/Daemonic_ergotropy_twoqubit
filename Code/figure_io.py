"""Shared figure paths and consistent publication styling for the AQT manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results"
MANUSCRIPT_DIR = ROOT / "Figures"

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#666666",
}


def configure_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.top": True,
        "ytick.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.35,
        "lines.markersize": 4.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def ensure_output_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)


def save_named_figure(fig: plt.Figure, figure_name: str) -> None:
    ensure_output_dirs()
    figure_path = Path(figure_name)
    if figure_path.suffix.lower() != ".png":
        figure_path = figure_path.with_suffix(".png")
    fig.savefig(MANUSCRIPT_DIR / figure_path.name, format="png", dpi=300)
