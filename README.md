# Two-Qubit Daemonic Ergotropy

This repository contains the Python scripts, generated figures, and numerical
verification outputs accompanying the manuscript *"Projective sufficiency and
exact spectral optimum for two-qubit daemonic ergotropy"*.

## Layout

- `Code/plot_aqt_figures.py`: self-contained script that generates all three
  manuscript figures (`figure1.png`–`figure3.png`), the Table of Contents
  graphic (`toc_graphic.png`), and the closed-form gain CSV files.
- `Code/closed_form_daemonic_ergotropy.py`: closed-form spectral optimum,
  optimal projective axis, finite-visibility gain, and random-axis validation.
- `Code/twoqubit_daemonic_ergotropy_numerics.py`: independent numerical
  verification across Werner states, Haar-random pure states, and
  Hilbert-Schmidt random mixed states (multi-start projective optimization and
  four-outcome POVM searches). Runs with optional `numba`/`tqdm` acceleration
  and falls back cleanly to pure NumPy.
- `Code/figure_io.py`: shared output paths and publication plotting style.
- `Code/requirements.txt`: Python package dependencies.
- `Figures/`: generated PNG figures (`figure1.png`, `figure2.png`,
  `figure3.png`, `toc_graphic.png`).
- `Results/`: generated CSV, NPZ, and JSON outputs.

## Environment

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r Code/requirements.txt
```

## Reproduction

Generate all figures, the ToC graphic, and closed-form CSV outputs:

```bash
python3 Code/plot_aqt_figures.py
```

Run the closed-form random-axis consistency check:

```bash
python3 Code/closed_form_daemonic_ergotropy.py
```

Run the full numerical verification suite:

```bash
python3 Code/twoqubit_daemonic_ergotropy_numerics.py
```
