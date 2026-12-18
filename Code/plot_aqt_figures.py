"""Generate all three figures for the AQT manuscript in a unified visual style.

Self-contained: computes all curves and phase regions directly from the closed-form
formulas without relying on precomputed .npz files.

Outputs (saved to Figures/):
  - figure1.png: Geometric schematic of prolate-ellipsoid containment in battery Bloch space.
  - figure2.png: Aligned diagonal axis-selection map (|a| = 0.35).
  - figure3.png: (a) Pure-state concurrence gain; (b) finite-visibility gain including a
                 collinear correlated state with a nonzero visibility threshold eta_0 = 0.5.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from closed_form_daemonic_ergotropy import (
    closed_form,
    daemonic_gain_star,
    daemonic_gain_visibility,
    pure_schmidt_bloch,
    save_csv,
)
from figure_io import (
    MANUSCRIPT_DIR,
    OKABE_ITO,
    RESULTS,
    configure_plot_style,
    ensure_output_dirs,
    save_named_figure,
)


def is_physical_diagonal_state(a: np.ndarray, b: np.ndarray, T: np.ndarray, tol: float = 1e-12) -> bool:
    I2 = np.eye(2, dtype=complex)
    paulis = (
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    )
    rho = np.kron(I2, I2)
    for i, si in enumerate(paulis):
        rho += a[i] * np.kron(si, I2)
        rho += b[i] * np.kron(I2, si)
        for j, sj in enumerate(paulis):
            rho += T[i, j] * np.kron(si, sj)
    rho *= 0.25
    eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    return bool(eigs[0] >= -tol)


def plot_geometry_schematic() -> None:
    """Two-dimensional cross-section illustrating the spectral prolate-ellipsoid optimum."""
    a_val = 0.42
    a = np.array([0.0, 0.0, a_val])
    theta = np.deg2rad(28.0)
    R = np.array([
        [np.cos(theta), 0.0, -np.sin(theta)],
        [0.0, 1.0, 0.0],
        [np.sin(theta), 0.0, np.cos(theta)],
    ])
    T = R @ np.diag([0.48, 0.25, 0.22]) @ R.T
    res = closed_form(a, T)
    gamma = res.positive_part
    L_star = res.L_star
    sqrt_gamma = float(np.sqrt(gamma))

    v_star = res.contact_vector
    if v_star[0] < 0:
        v_star = -v_star
    M = T @ T.T - np.outer(a, a)
    _vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
    u_star = vecs[:, -1]
    if np.dot(u_star, v_star) < 0:
        u_star = -u_star

    phi = np.linspace(0.0, 2.0 * np.pi, 400)
    corr_pts = T @ np.vstack([np.cos(phi), np.zeros_like(phi), np.sin(phi)])
    prolate_x = sqrt_gamma * np.cos(phi)
    prolate_z = L_star * np.sin(phi)

    fig, ax = plt.subplots(figsize=(4.1, 3.65))
    ax.fill(prolate_x, prolate_z, color="#E8E8E8", alpha=0.85, zorder=1)
    ax.plot(prolate_x, prolate_z, color=OKABE_ITO["black"], linestyle="--", linewidth=1.25,
            label=r"$\ell(\mathbf{a},\mathbf{v})=\mathcal{L}^\star$", zorder=2)

    ax.fill(corr_pts[0], corr_pts[2], color="#C8DCEC", alpha=0.92, zorder=3)
    ax.plot(corr_pts[0], corr_pts[2], color=OKABE_ITO["blue"], linestyle="-", linewidth=1.45,
            label=r"$\{\mathbf{T}\mathbf{n}:\|\mathbf{n}\|=1\}$", zorder=4)

    # Coordinate axes through origin
    ax.axhline(0.0, color=OKABE_ITO["gray"], linewidth=0.55, zorder=0)
    ax.axvline(0.0, color=OKABE_ITO["gray"], linewidth=0.55, zorder=0)

    # Focal distance segments from +/- a to v_star
    ax.plot([0.0, v_star[0]], [a_val, v_star[2]], color=OKABE_ITO["vermillion"],
            linewidth=1.15, linestyle="-", zorder=5)
    ax.plot([0.0, v_star[0]], [-a_val, v_star[2]], color=OKABE_ITO["vermillion"],
            linewidth=1.15, linestyle="-", zorder=5)

    # Foci at +a and -a
    ax.scatter([0.0, 0.0], [a_val, -a_val], s=32, color=OKABE_ITO["black"], zorder=6)
    ax.text(0.035, a_val + 0.025, r"$+\mathbf{a}$", ha="left", va="bottom", fontsize=9.5)
    ax.text(0.035, -a_val - 0.025, r"$-\mathbf{a}$", ha="left", va="top", fontsize=9.5)

    # Contact points +/- v_star and outward normal u_star
    ax.scatter([v_star[0], -v_star[0]], [v_star[2], -v_star[2]], s=36,
               color=OKABE_ITO["vermillion"], edgecolor="white", linewidth=0.5, zorder=7)
    ax.annotate(
        "", xy=(v_star[0] + 0.17 * u_star[0], v_star[2] + 0.17 * u_star[2]),
        xytext=(v_star[0], v_star[2]),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["green"], lw=1.5),
        zorder=8,
    )
    ax.text(v_star[0] + 0.17 * u_star[0] + 0.02, v_star[2] + 0.17 * u_star[2] + 0.015,
            r"$\mathbf{u}_\star$", ha="left", va="bottom", fontsize=9.5, color=OKABE_ITO["green"])
    # Place v_star = T n_star clearly outside the dashed ellipse with a short leader gap
    ax.text(v_star[0] + 0.09, v_star[2] - 0.13, r"$\mathbf{v}_\star=\mathbf{T}\mathbf{n}_\star$",
            ha="left", va="top", fontsize=9.2, color=OKABE_ITO["vermillion"])

    # Transverse semi-axis sqrt(gamma): placed cleanly BELOW the dashed prolate ellipse
    y_dim = -L_star - 0.095
    ax.annotate("", xy=(-sqrt_gamma, y_dim), xytext=(0.0, y_dim),
                arrowprops=dict(arrowstyle="<->", color=OKABE_ITO["black"], lw=0.9), zorder=6)
    ax.plot([-sqrt_gamma, -sqrt_gamma], [0.0, y_dim - 0.015],
            color=OKABE_ITO["gray"], linestyle=":", linewidth=0.8, zorder=2)
    ax.plot([0.0, 0.0], [-L_star, y_dim - 0.015],
            color=OKABE_ITO["gray"], linestyle=":", linewidth=0.8, zorder=2)
    ax.text(-0.5 * sqrt_gamma, y_dim - 0.035, r"$\sqrt{\gamma}$",
            ha="center", va="top", fontsize=9.2)

    # Longitudinal semi-axis L_star: placed cleanly LEFT of the dashed prolate ellipse
    x_dim = -sqrt_gamma - 0.11
    ax.annotate("", xy=(x_dim, L_star), xytext=(x_dim, 0.0),
                arrowprops=dict(arrowstyle="<->", color=OKABE_ITO["black"], lw=0.9), zorder=6)
    ax.plot([x_dim - 0.015, 0.0], [L_star, L_star],
            color=OKABE_ITO["gray"], linestyle=":", linewidth=0.8, zorder=2)
    ax.plot([x_dim - 0.015, -sqrt_gamma], [0.0, 0.0],
            color=OKABE_ITO["gray"], linestyle=":", linewidth=0.8, zorder=2)
    ax.text(x_dim - 0.03, 0.50 * L_star, r"$\mathcal{L}^\star$",
            ha="right", va="center", fontsize=9.2)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.78, 0.94)
    ax.set_ylim(-0.88, 0.84)
    ax.set_xlabel(r"$v_x$")
    ax.set_ylabel(r"$v_z$")
    ax.set_xticks([-0.5, 0.0, 0.5])
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.01),
              ncol=2, fontsize=8.4, handlelength=1.9, columnspacing=1.2)

    save_named_figure(fig, "figure1.png")
    plt.close(fig)


def plot_aligned_region() -> None:
    """Plot the aligned-diagonal axis-selection map directly from the closed form."""
    a_abs = 0.35
    x = np.linspace(0.0, 1.15, 400)
    y = np.linspace(0.0, 1.15, 400)
    X, Y = np.meshgrid(x, y)
    # 0 = equatorial maximizer (Y^2 >= X^2 - a^2), 1 = axial maximizer (Y^2 < X^2 - a^2)
    region = (X**2 - a_abs**2 > Y**2).astype(float)

    threshold_x = np.linspace(a_abs, 1.15, 400)
    threshold_y = np.sqrt(np.maximum(0.0, threshold_x**2 - a_abs**2))

    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.contourf(X, Y, region, levels=[-0.5, 0.5, 1.5],
                colors=["#E8E8E8", "#C8DCEC"], alpha=1.0)
    ax.plot(threshold_x, threshold_y, color=OKABE_ITO["black"], linestyle="--",
            linewidth=1.2, label=r"$t_\perp^2=t_3^2-a^2$")
    ax.plot([a_abs, a_abs], [0, 0.02], color=OKABE_ITO["black"], linewidth=0.8)
    ax.text(0.17, 0.86, "equatorial\nmaximizer", transform=ax.transAxes,
            ha="center", va="center")
    ax.text(0.76, 0.17, "axial\nmaximizer", transform=ax.transAxes,
            ha="center", va="center")
    ax.set_xlabel(r"$|t_3|$")
    ax.set_ylabel(r"$t_\perp$")
    ax.set_xlim(0, 1.15)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper right", handlelength=2.4)
    save_named_figure(fig, "figure2.png")
    plt.close(fig)


def plot_closed_form_gains() -> None:
    """Plot pure-state concurrence gain and finite-visibility gain (figure3.png)."""
    plt.rcParams.update({
        "font.size": 16,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 10.5,
        "axes.linewidth": 1.15,
        "lines.linewidth": 1.5,
    })

    C_values = np.linspace(0.0, 1.0, 201)
    pure_rows = []
    for C in C_values:
        a, T = pure_schmidt_bloch(C)
        pure_rows.append((C, daemonic_gain_star(a, T)))
    save_csv(RESULTS / "pure_state_concurrence_gain_closed_form.csv",
             ["concurrence", "gain_over_omega"], pure_rows)

    state_specs = [
        ("pure C=0.8", r"pure, $C=0.8$",
         np.array([0.0, 0.0, np.sqrt(1.0 - 0.8**2)]),
         np.array([0.0, 0.0, np.sqrt(1.0 - 0.8**2)]),
         np.diag([0.8, -0.8, 1.0]), OKABE_ITO["blue"], "-"),
        ("Bell diagonal", "Bell diag.", np.zeros(3), np.zeros(3),
         np.diag([0.55, 0.25, 0.15]), OKABE_ITO["vermillion"], "--"),
        ("aligned mixed", "aligned", np.array([0.0, 0.0, 0.20]), np.zeros(3),
         np.diag([0.22, 0.22, 0.50]), OKABE_ITO["green"], "-."),
        ("collinear", "collinear", np.array([0.0, 0.0, 0.30]), np.zeros(3),
         np.diag([0.0, 0.0, 0.60]), OKABE_ITO["purple"], ":"),
    ]
    for label, _pl, a, b, T, _c, _ls in state_specs:
        assert is_physical_diagonal_state(a, b, T), f"Non-physical state: {label}"

    eta_values = np.linspace(0.0, 1.0, 201)
    with open(RESULTS / "visibility_gain_closed_form.csv", "w", encoding="utf-8", newline="") as handle:
        handle.write("eta,state,gain_over_omega\n")
        for eta in eta_values:
            for csv_label, _plot_label, a, _b, T, _color, _ls in state_specs:
                handle.write(f"{eta:.12g},{csv_label},{daemonic_gain_visibility(a, T, eta):.12g}\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.06, 2.85))
    pure = np.array(pure_rows, dtype=float)
    ax1.plot(pure[:, 0], pure[:, 1], color=OKABE_ITO["black"], linewidth=1.6)
    ax1.set_xlabel(r"concurrence $C$")
    ax1.set_ylabel(r"$\Delta W_D^\star/\omega$")
    ax1.text(0.04, 0.94, "(a)", transform=ax1.transAxes, va="top", ha="left")
    ax1.minorticks_on()

    for _csv_label, plot_label, a, _b, T, color, ls in state_specs:
        gains = [daemonic_gain_visibility(a, T, eta) for eta in eta_values]
        ax2.plot(eta_values, gains, color=color, linestyle=ls, linewidth=1.75 if ls == ":" else 1.5,
                 label=plot_label)
    ax2.set_xlabel(r"readout visibility $\eta$")
    ax2.set_ylabel(r"$\Delta W_{D,\eta}^\star/\omega$")
    ax2.text(0.04, 0.94, "(b)", transform=ax2.transAxes, va="top", ha="left")
    ax2.minorticks_on()
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.87),
               fontsize=9.4, handlelength=1.45, handletextpad=0.45,
               labelspacing=0.30, borderaxespad=0.2)
    fig.subplots_adjust(wspace=0.40)

    ensure_output_dirs()
    fig.savefig(MANUSCRIPT_DIR / "figure3.png", format="png", dpi=300)
    plt.close(fig)




def plot_toc_graphic() -> None:
    """Generate a crisp 55 mm x 50 mm (300 DPI) ToC graphic based on Fig. 1 geometry."""
    a_val = 0.42
    a = np.array([0.0, 0.0, a_val])
    theta = np.deg2rad(28.0)
    R = np.array([
        [np.cos(theta), 0.0, -np.sin(theta)],
        [0.0, 1.0, 0.0],
        [np.sin(theta), 0.0, np.cos(theta)],
    ])
    T = R @ np.diag([0.48, 0.25, 0.22]) @ R.T
    res = closed_form(a, T)
    gamma = res.positive_part
    L_star = res.L_star
    sqrt_gamma = float(np.sqrt(gamma))

    v_star = res.contact_vector
    if v_star[0] < 0:
        v_star = -v_star
    M = T @ T.T - np.outer(a, a)
    _vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
    u_star = vecs[:, -1]
    if np.dot(u_star, v_star) < 0:
        u_star = -u_star

    phi = np.linspace(0.0, 2.0 * np.pi, 400)
    corr_pts = T @ np.vstack([np.cos(phi), np.zeros_like(phi), np.sin(phi)])
    prolate_x = sqrt_gamma * np.cos(phi)
    prolate_z = L_star * np.sin(phi)

    fig = plt.figure(figsize=(55.0 / 25.4, 50.0 / 25.4), dpi=300)
    ax = fig.add_axes([0.03, 0.03, 0.94, 0.94])
    ax.set_facecolor("white")
    ax.fill(prolate_x, prolate_z, color="#E8E8E8", alpha=0.92, zorder=1)
    ax.plot(prolate_x, prolate_z, color=OKABE_ITO["black"], linestyle="--", linewidth=1.3, zorder=2)
    ax.fill(corr_pts[0], corr_pts[2], color="#C8DCEC", alpha=0.96, zorder=3)
    ax.plot(corr_pts[0], corr_pts[2], color=OKABE_ITO["blue"], linestyle="-", linewidth=1.6, zorder=4)
    ax.plot([0.0, v_star[0]], [a_val, v_star[2]], color=OKABE_ITO["vermillion"], linewidth=1.3, zorder=5)
    ax.plot([0.0, v_star[0]], [-a_val, v_star[2]], color=OKABE_ITO["vermillion"], linewidth=1.3, zorder=5)
    ax.scatter([0.0, 0.0], [a_val, -a_val], s=26, color=OKABE_ITO["black"], zorder=6)
    ax.scatter([v_star[0], -v_star[0]], [v_star[2], -v_star[2]], s=30,
               color=OKABE_ITO["vermillion"], edgecolor="white", linewidth=0.5, zorder=7)
    ax.annotate(
        "", xy=(v_star[0] + 0.19 * u_star[0], v_star[2] + 0.19 * u_star[2]),
        xytext=(v_star[0], v_star[2]),
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["green"], lw=1.6),
        zorder=8,
    )
    ax.text(0.04, a_val + 0.03, r"$+\mathbf{a}$", fontsize=8.0, ha="left", va="bottom")
    ax.text(0.04, -a_val - 0.03, r"$-\mathbf{a}$", fontsize=8.0, ha="left", va="top")
    ax.text(v_star[0] + 0.19 * u_star[0] + 0.02, v_star[2] + 0.19 * u_star[2] + 0.01,
            r"$\mathbf{u}_\star$", fontsize=8.2, color=OKABE_ITO["green"], ha="left", va="bottom")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.62, 0.80)
    ax.set_ylim(-0.68, 0.68)
    ax.axis("off")

    ensure_output_dirs()
    fig.savefig(MANUSCRIPT_DIR / "toc_graphic.png", format="png", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    configure_plot_style()
    plot_geometry_schematic()
    configure_plot_style()
    plot_aligned_region()
    configure_plot_style()
    plot_toc_graphic()
    plot_closed_form_gains()
    print("Generated figure1.png, figure2.png, figure3.png, and toc_graphic.png in Figures/.")


if __name__ == "__main__":
    main()
