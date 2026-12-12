"""Unified IEEE TAES Vector Figure Generator for AERL-REND-2026 (v2 High-Contrast Edition).

Strictly imports papers/rendezvous/experiments/paper_style.py (Times New Roman,
1:1 IEEE column width 3.45 / 7.10 in, 9.5-10 pt typography, unified palette,
draw_raincloud(), save_fig()).

Generates all 6 publication-ready vector PDFs in manuscript/images/figures/:
  0. fig_problem_geometry.pdf     (Single-col, 3.45 x 2.45 in) — LEO LVLH & Hollow-Shell Schematic
  1. fig1_framework.pdf           (Double-col, 7.10 x 2.95 in) — Vivid 3-Zone Architecture w/ Glyphs
  2. fig2_trajectory_contrast.pdf (Double-col, 7.10 x 4.45 in) — Intuitive 2x3 Phase/Trajectory Contrast
  3. fig3_raincloud_fuel.pdf      (Double-col, 7.10 x 2.80 in) — Raincloud Fuel Distributions
  4. fig4_robustness_sweeps.pdf   (Double-col, 7.10 x 2.40 in) — Fault & Noise Stress Curves
  5. fig5_learning_ablation.pdf   (Double-col, 7.10 x 2.65 in) — High-Contrast Failure Breakdown & Log-Scale Efficiency
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

_SCRIPTS_DIR = Path(__file__).resolve().parent
_EXP_DIR = _SCRIPTS_DIR.parent
_PAPER_DIR = _EXP_DIR.parent
_RES = _EXP_DIR / "results"
_FIG_DIR = _PAPER_DIR / "manuscript" / "images" / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(_EXP_DIR))
from paper_style import (  # noqa: E402
    COLORS,
    DOUBLE_COL_W,
    METHOD_STYLES,
    SINGLE_COL_W,
    apply_paper_style,
    draw_raincloud,
    save_fig,
)


def _load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _draw_spacecraft_cad(ax, cx, cy, scale=1.0, angle_deg=0.0, color="#163A5F", thrust_vec=None):
    """Draw a clean monochrome/navy orthographic CAD spacecraft symbol."""
    ang = np.radians(angle_deg)
    ca, sa = np.cos(ang), np.sin(ang)

    def rot(pts):
        arr = np.asarray(pts, dtype=float) * scale
        R = np.array([[ca, -sa], [sa, ca]])
        return (arr @ R.T) + np.array([cx, cy])

    strut = rot([[0.0, -3.1], [0.0, 3.1]])
    ax.plot(strut[:, 0], strut[:, 1], color=color, lw=0.75, zorder=5)
    for side in (-1, 1):
        panel = rot([[-0.55, side * 1.15], [0.55, side * 1.15], [0.55, side * 3.15], [-0.55, side * 3.15]])
        ax.add_patch(mpatches.Polygon(panel, closed=True, facecolor="#EEF2F6", edgecolor=color, lw=0.75, zorder=6))
        mid = rot([[-0.55, side * 2.15], [0.55, side * 2.15]])
        ax.plot(mid[:, 0], mid[:, 1], color=color, lw=0.45, alpha=0.7, zorder=7)
    bus = rot([[-0.95, -0.95], [0.95, -0.95], [0.95, 0.95], [-0.95, 0.95]])
    ax.add_patch(mpatches.Polygon(bus, closed=True, facecolor=color, edgecolor="#1F2933", lw=0.75, zorder=8))
    if thrust_vec is not None:
        dx, dy = thrust_vec
        ax.annotate(
            "",
            xy=(cx + dx * 4.5 * scale, cy + dy * 4.5 * scale),
            xytext=(cx + dx * 1.1 * scale, cy + dy * 1.1 * scale),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=color, lw=1.0),
            zorder=9,
        )


def make_fig0_problem_geometry():
    """Fig. 2 (Section II): Clean Symbolic LVLH Orbital Geometry (Monochrome Slate + Navy Accent)."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W, 2.30))
    ax.set_xlim(-14, 102)
    ax.set_ylim(-15, 62)
    ax.axis("off")

    DARK = COLORS["text"]
    SLATE = COLORS["classical"]
    NAVY = COLORS["proposed"]

    tx, ty = 24.0, 26.0

    # Curved reference orbit arc (symbolic only, no numbers)
    th = np.linspace(-0.26, 0.56, 120)
    R_orb = 155.0
    ox = tx + R_orb * np.sin(th)
    oy = ty - R_orb + R_orb * np.cos(th)
    ax.plot(ox, oy, color="#94A3B8", ls="--", lw=0.95, zorder=1)
    ax.text(84.0, 12.0, "Reference Orbit", fontsize=7.0, color=SLATE, ha="center", va="bottom")

    # Nadir arrow (To Earth Center)
    ax.annotate("", xy=(tx, -10.5), xytext=(tx, 9.5),
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", color="#94A3B8", lw=0.85), zorder=1)
    ax.text(tx - 2.0, -11.5, "To Earth Center", fontsize=6.9, color=SLATE, va="center", ha="right")

    # Nested Hollow Capture Shell (monochrome/navy palette ONLY)
    ax.add_patch(mpatches.Circle((tx, ty), 15.2, facecolor=NAVY, alpha=0.07, edgecolor=NAVY, lw=1.1, zorder=2))
    ax.add_patch(mpatches.Circle((tx, ty), 7.6, facecolor="#FFFFFF", edgecolor="none", zorder=2.5))
    ax.add_patch(mpatches.Circle((tx, ty), 7.6, facecolor="#CBD5E1", alpha=0.35, edgecolor=DARK, lw=1.05, ls="--", hatch="////", zorder=3))
    _draw_spacecraft_cad(ax, tx, ty, scale=1.30, angle_deg=0, color=SLATE)
    ax.text(tx - 16.5, ty + 6.5, "Target", fontsize=7.0, color=SLATE, ha="right", va="center")

    # Orthogonal LVLH triad
    ax.annotate("", xy=(tx, ty + 29.0), xytext=(tx, ty + 15.4),
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", color=DARK, lw=0.95), zorder=5)
    ax.text(tx + 2.2, ty + 28.0, r"$\hat{\mathbf{r}}\,(x)$ Radial", fontsize=7.2, color=DARK)

    ax.annotate("", xy=(tx + 28.5, ty), xytext=(tx + 15.4, ty),
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", color=DARK, lw=0.95), zorder=5)
    ax.text(tx + 29.5, ty + 0.8, r"$\hat{\mathbf{t}}\,(y)$ Along-Track", fontsize=7.2, color=DARK, va="center")

    ax.plot(tx - 12.0, ty + 19.5, marker="o", ms=5.0, mfc="white", mec=DARK, mew=0.85, zorder=6)
    ax.plot(tx - 12.0, ty + 19.5, marker=".", ms=2.1, color=DARK, zorder=7)
    ax.text(tx - 9.2, ty + 19.5, r"$\hat{\mathbf{h}}\,(z)$", fontsize=7.2, color=DARK, va="center")

    # Chaser spacecraft (CAD symbol + navy thrust vector F_t)
    cx, cy = 80.0, 48.0
    _draw_spacecraft_cad(ax, cx, cy, scale=1.50, angle_deg=22, color=NAVY, thrust_vec=(0.88, 0.42))
    ax.text(cx + 8.5, cy + 5.2, r"$\mathbf{F}_t$", fontsize=7.3, color=NAVY, ha="left", va="center", fontweight="bold")
    ax.text(cx - 1.5, cy + 9.0, "Chaser", fontsize=7.4, color=NAVY, ha="center", fontweight="bold")

    # Smooth approach trajectory arc
    t_curve = np.linspace(0, 1, 80)
    px = (1 - t_curve) ** 2 * cx + 2 * (1 - t_curve) * t_curve * 57.0 + t_curve ** 2 * (tx + 11.2)
    py = (1 - t_curve) ** 2 * cy + 2 * (1 - t_curve) * t_curve * 50.5 + t_curve ** 2 * (ty + 4.8)
    ax.plot(px, py, color=NAVY, lw=1.45, zorder=4)
    ax.annotate("", xy=(tx + 11.2, ty + 4.8), xytext=(px[-6], py[-6]),
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22", color=NAVY, lw=1.4), zorder=5)

    # Symbolic relative position vector p_t (no concrete numbers)
    ax.annotate("", xy=(cx - 3.0, cy - 2.0), xytext=(tx + 14.5, ty + 6.0),
                arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.8, ls=":"), zorder=4)
    ax.text(58.5, 29.8, r"Relative Range $\|\mathbf{p}_t\|_2$", fontsize=6.8, color=DARK, ha="center", rotation=20)

    # Symbolic leader callouts (zero concrete numbers, restrained monochrome/navy)
    ax.annotate("Keep-Out Zone\n" + r"($\|\mathbf{p}\|_2 < r_{\mathrm{koz}}$)",
                xy=(tx - 5.4, ty - 4.4), xytext=(-12.5, 1.5),
                fontsize=6.9, color=DARK, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=DARK, lw=0.85, connectionstyle="arc3,rad=-0.08"))
    ax.annotate("Hollow Capture Shell\n" + r"($r_{\mathrm{koz}} \leq \|\mathbf{p}\|_2 < r_{\mathrm{goal}}$)",
                xy=(tx + 9.5, ty - 11.5), xytext=(42.0, -12.5),
                fontsize=6.9, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85, connectionstyle="arc3,rad=0.08"))

    save_fig(fig, _FIG_DIR / "fig_problem_geometry.pdf")
    print("Saved fig_problem_geometry.pdf")


def make_fig1_framework():
    """Fig. 1: Refined, Vivid IEEE TAES Feedback Control Block Diagram (Harmonious Navy-Slate Palette)."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    DARK = COLORS["text"]
    SLATE = COLORS["classical"]
    NAVY = COLORS["proposed"]
    STEEL = COLORS["secondary"]
    RED = COLORS["constraint"]

    def card(x, y, w, h, title, border=NAVY, fill="#FFFFFF", hdr="#EAF0F6", title_col=NAVY, lw=1.05):
        # Soft architectural drop shadow
        ax.add_patch(mpatches.FancyBboxPatch(
            (x + 0.35, y - 0.35), w, h, boxstyle="round,pad=0.12,rounding_size=0.8",
            facecolor="#DCE4EE", edgecolor="none", alpha=0.55, zorder=2,
        ))
        # Main rounded card
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.8",
            facecolor=fill, edgecolor=border, linewidth=lw, zorder=3,
        ))
        # Crisp top header strip
        hh = 2.9
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.12,rounding_size=0.8",
            facecolor=hdr, edgecolor=border, linewidth=0.75, zorder=4,
        ))
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=6.9, fontweight="bold", color=title_col, zorder=5)

    def junction(cx, cy, r, sym, border=NAVY, fill="#FFFFFF"):
        ax.add_patch(mpatches.Circle((cx + 0.2, cy - 0.2), r, facecolor="#DCE4EE", edgecolor="none", alpha=0.6, zorder=5))
        ax.add_patch(mpatches.Circle((cx, cy), r, facecolor=fill, edgecolor=border, lw=1.15, zorder=6))
        ax.text(cx, cy, sym, ha="center", va="center", fontsize=8.8, fontweight="bold", color=border, zorder=7)

    def arrow(x1, y1, x2, y2, color=DARK, ls="-", lw=1.05):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.22",
                            color=color, lw=lw, linestyle=ls),
            zorder=8,
        )

    def dot(x, y, color=DARK):
        ax.scatter([x], [y], s=11, color=color, zorder=9)

    # --- Outer Controller & Plant Enclosures ---
    ax.add_patch(mpatches.FancyBboxPatch(
        (6.8, 3.6), 60.8, 38.4, boxstyle="round,pad=0.2,rounding_size=1.2",
        facecolor="#F6F9FC", edgecolor=NAVY, linewidth=1.0, linestyle="--", zorder=1,
    ))
    # Sleek navy title pill for Controller
    ax.add_patch(mpatches.FancyBboxPatch(
        (17.7, 40.3), 39.0, 2.7, boxstyle="round,pad=0.15,rounding_size=0.9",
        facecolor=NAVY, edgecolor="none", zorder=5,
    ))
    ax.text(37.2, 41.65, "PAS-RL Closed-Loop Guidance Controller", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#FFFFFF", zorder=6)

    ax.add_patch(mpatches.FancyBboxPatch(
        (71.4, 15.8), 27.6, 26.2, boxstyle="round,pad=0.2,rounding_size=1.2",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9, linestyle=":", zorder=1,
    ))
    ax.add_patch(mpatches.FancyBboxPatch(
        (76.2, 40.3), 18.0, 2.7, boxstyle="round,pad=0.15,rounding_size=0.9",
        facecolor=SLATE, edgecolor="none", zorder=5,
    ))
    ax.text(85.2, 41.65, "Spacecraft & Plant", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#FFFFFF", zorder=6)

    # --- Block 1: Adaptive CWH Prior + Bang-Coast-Bang Technical Glyph ---
    card(11.4, 27.6, 17.6, 10.0, "Adaptive CWH Prior", border=NAVY, hdr="#EAF0F6", title_col=NAVY)
    # Minimal bang-coast-bang pulse icon on left
    bx = [12.3, 12.3, 13.7, 13.7, 15.8, 15.8, 17.2, 17.2]
    by = [29.2, 32.9, 32.9, 29.2, 29.2, 32.9, 32.9, 29.2]
    ax.fill_between(bx, 29.2, by, color=NAVY, alpha=0.16, zorder=4)
    ax.plot(bx, by, color=NAVY, lw=1.1, zorder=5)
    ax.text(23.1, 32.4, "Analytical STM", ha="center", va="center", fontsize=6.4, color=DARK, zorder=5)
    ax.text(23.1, 29.7, r"Bang-coast $\mathbf{u}_{\mathrm{prior}}$", ha="center", va="center", fontsize=6.4, color=NAVY, fontweight="bold", zorder=5)

    # --- Block 2: Residual RL Actor + Minimal MLP Topology Glyph ---
    card(11.4, 15.6, 17.6, 9.6, "Residual RL Actor", border=NAVY, hdr="#EAF0F6", title_col=NAVY)
    lx = [12.6, 14.7, 16.8]
    lys = [[17.3, 19.2, 21.1], [16.7, 18.4, 20.1, 21.8], [18.1, 20.4]]
    for i in range(2):
        for y1 in lys[i]:
            for y2 in lys[i + 1]:
                ax.plot([lx[i], lx[i + 1]], [y1, y2], color="#94A3B8", lw=0.5, zorder=4)
    for xl, ys in zip(lx, lys):
        ax.scatter([xl] * len(ys), ys, s=9, color=STEEL, edgecolor=NAVY, lw=0.45, zorder=5)
    ax.text(23.5, 20.3, r"$2\times 64$ MLP ($\pi_\theta$)", ha="center", va="center", fontsize=6.2, color=DARK, zorder=5)
    ax.text(23.5, 17.6, r"Gate $g_t$, $\Delta\mathbf{u}_t$", ha="center", va="center", fontsize=6.2, color=NAVY, fontweight="bold", zorder=5)

    # --- Gating Multiplier (x) & Summing Junction (+) ---
    junction(34.6, 32.6, 1.9, r"$\times$", border=NAVY)
    junction(41.6, 32.6, 1.9, r"$+$", border=NAVY)

    # --- Block 3: DT-BCBF Safety Filter + Barrier Deflection Glyph ---
    card(47.4, 27.6, 18.4, 10.0, "DT-BCBF Safety Filter", border=NAVY, fill="#EEF4FA", hdr="#DCE7F3", title_col=NAVY, lw=1.25)
    sx = np.linspace(48.3, 53.8, 25)
    sy = 29.2 + 0.13 * (sx - 48.3) ** 2
    ax.fill_between(sx, 28.4, sy, color=RED, alpha=0.18, zorder=4)
    ax.plot(sx, sy, color=RED, ls="--", lw=0.85, zorder=5)
    ax.annotate("", xy=(53.4, 33.4), xytext=(49.0, 32.1),
                arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=NAVY, lw=1.1), zorder=6)
    ax.text(50.9, 28.9, "$h<0$", ha="center", va="center", fontsize=5.6, color=RED, fontweight="bold", zorder=5)
    ax.text(59.8, 32.4, r"$h(\hat{\mathbf{x}}_{t+1})\geq(1-\alpha_h)h$", ha="center", va="center", fontsize=6.0, color=DARK, zorder=5)
    ax.text(59.8, 29.7, "1-D box bisection", ha="center", va="center", fontsize=6.3, color=NAVY, fontweight="bold", zorder=5)

    # --- Block 4: Online RADE Estimator (Feedback Path) + Fault-ID Convergence Glyph ---
    card(32.0, 5.2, 31.4, 9.2, "Online RADE Estimator (K-step RLS)", border=STEEL, hdr="#E7F1F5", title_col=STEEL)
    rx = np.linspace(33.2, 40.2, 28)
    ry = 6.9 + 3.6 * np.exp(-(rx - 33.2) / 1.9) + 0.10 * np.sin(rx * 5)
    ax.plot([33.2, 40.2], [6.9, 6.9], color=RED, ls="--", lw=0.8, zorder=4)
    ax.plot(rx, ry, color=STEEL, lw=1.2, zorder=5)
    ax.text(36.7, 5.9, r"$\hat{a}_{\mathrm{eff}}\!\to\!a_{\mathrm{true}}$", ha="center", va="center", fontsize=5.9, color=DARK, zorder=5)
    ax.text(52.2, 9.6, r"Per-axis authority $\hat{\mathbf{a}}_{\mathrm{eff},t}$", ha="center", va="center", fontsize=6.4, color=DARK, zorder=5)
    ax.text(52.2, 7.0, r"Residual $\hat{\mathbf{d}}_t$ ($64\times$ noise cut)", ha="center", va="center", fontsize=6.3, color=STEEL, fontweight="bold", zorder=5)

    # --- Right Zone: 3-Axis RCS + Orbital Plant + Clean CAD Spacecraft Glyph ---
    card(72.6, 26.8, 11.4, 9.6, "3-Axis RCS", border=SLATE, hdr="#EEF2F6", title_col=DARK)
    ax.text(78.3, 31.3, r"$F_{\max}\mathrm{diag}(\boldsymbol{\eta})$", ha="center", va="center", fontsize=6.4, color=DARK, zorder=5)
    ax.text(78.3, 28.6, "Mass / Fault", ha="center", va="center", fontsize=6.2, color=RED, fontweight="bold", zorder=5)

    card(86.0, 26.8, 11.8, 9.6, "Orbital Plant", border=SLATE, hdr="#EEF2F6", title_col=DARK)
    # Tiny crisp CAD orbit/spacecraft icon inside Orbital Plant
    th_m = np.linspace(-0.7, 0.7, 30)
    ax.plot(91.9 + 4.8 * np.sin(th_m), 28.8 + 1.8 * np.cos(th_m) - 1.2, color="#94A3B8", ls="--", lw=0.75, zorder=4)
    ax.add_patch(mpatches.Circle((89.3, 29.5), 1.2, facecolor=NAVY, alpha=0.14, edgecolor=NAVY, lw=0.7, zorder=4))
    ax.scatter([89.3], [29.5], s=7, color=SLATE, zorder=5)
    ax.scatter([94.4], [30.2], s=10, marker="s", color=NAVY, zorder=5)
    ax.text(91.9, 32.3, r"CWH / ECI+$J_2$", ha="center", va="center", fontsize=6.2, color=DARK, zorder=5)

    # Sensor noise summing junction (+)
    junction(91.9, 19.6, 1.65, r"$+$", border=SLATE)
    ax.text(97.8, 19.6, r"$\mathbf{w}_t$", fontsize=7.0, color=SLATE, va="center", ha="left")
    arrow(97.1, 19.6, 93.6, 19.6, color=SLATE)

    # Top Fault & Perturbation injection arrows (cleanly below header pill!)
    ax.text(78.3, 38.6, r"Fault $\boldsymbol{\eta}$", fontsize=6.3, color=RED, ha="center", fontweight="bold")
    arrow(78.3, 37.7, 78.3, 36.4, color=RED, lw=0.85)
    ax.text(91.9, 38.6, r"Perturb. $\mathbf{d}_t$", fontsize=6.3, color=SLATE, ha="center")
    arrow(91.9, 37.7, 91.9, 36.4, color=SLATE, lw=0.85)

    # --- Orthogonal Signal Wiring (Zero Crossing, Clean Labels) ---
    # Capture Shell reference input
    ax.text(0.5, 34.0, "Capture\nShell", fontsize=6.8, color=DARK, ha="left", va="center", fontweight="bold")
    arrow(5.6, 33.8, 11.4, 33.8, color=DARK)

    # Forward control chain
    arrow(29.0, 32.6, 32.6, 32.6, color=NAVY)
    ax.text(30.8, 34.1, r"$\mathbf{u}_{\mathrm{prior}}$", fontsize=6.5, color=NAVY, ha="center")

    arrow(36.5, 32.6, 39.6, 32.6, color=NAVY)

    arrow(43.5, 32.6, 47.4, 32.6, color=NAVY)
    ax.text(45.4, 34.1, r"$\mathbf{u}_{\mathrm{des}}$", fontsize=6.5, color=NAVY, ha="center")

    arrow(65.8, 32.6, 72.6, 32.6, color=NAVY, lw=1.3)
    ax.text(69.2, 34.2, r"$\mathbf{u}_{\mathrm{safe},t}$", fontsize=6.8, color=NAVY, ha="center", fontweight="bold")

    arrow(84.0, 31.6, 86.0, 31.6, color=DARK)

    # Residual RL Actor -> (x) and (+)
    ax.plot([29.0, 34.6], [21.8, 21.8], color=NAVY, lw=1.0, zorder=5)
    arrow(34.6, 21.8, 34.6, 30.6, color=NAVY)
    ax.text(33.5, 25.8, r"$g_t$", fontsize=6.7, color=NAVY, ha="right")

    ax.plot([29.0, 41.6], [18.6, 18.6], color=NAVY, lw=1.0, zorder=5)
    arrow(41.6, 18.6, 41.6, 30.6, color=NAVY)
    ax.text(40.6, 25.8, r"$\rho\Delta\mathbf{u}_t$", fontsize=6.7, color=NAVY, ha="right")

    # Plant output -> Sensor (+) -> Feedback bus o_t
    arrow(91.9, 26.8, 91.9, 21.3, color=DARK)
    ax.text(92.9, 24.0, r"$\mathbf{x}_{t+1}$", fontsize=6.6, color=DARK, ha="left")

    # Main feedback bus o_t into RADE
    ax.plot([91.9, 91.9, 63.4], [17.9, 9.2, 9.2], color=DARK, lw=1.05, zorder=5)
    arrow(67.2, 9.2, 63.4, 9.2, color=DARK)
    ax.text(79.2, 10.6, r"Public 6-D LVLH Obs. $\mathbf{o}_t$", fontsize=6.7, color=DARK, ha="center", fontweight="bold")

    # Tap u_safe into RADE (dashed slate)
    dot(69.2, 32.6, color=NAVY)
    ax.plot([69.2, 69.2, 63.4], [32.6, 11.8, 11.8], color=SLATE, lw=0.85, ls="--", zorder=5)
    arrow(66.5, 11.8, 63.4, 11.8, color=SLATE, ls="--", lw=0.85)

    # Feedback o_t continues to left rail x=8.8 -> RL Actor & CWH Prior
    dot(76.8, 9.2, color=DARK)
    ax.plot([76.8, 76.8, 8.8, 8.8], [9.2, 1.4, 1.4, 30.8], color=DARK, lw=1.05, zorder=5)
    arrow(8.8, 30.8, 11.4, 30.8, color=DARK)
    dot(8.8, 20.4, color=DARK)
    arrow(8.8, 20.4, 11.4, 20.4, color=DARK)

    # Online RADE adaptation bus (steel dash-dot) -> DT-BCBF, RL Actor, CWH Prior
    arrow(56.6, 14.4, 56.6, 27.6, color=STEEL, ls="-.", lw=1.1)
    ax.text(57.5, 21.0, r"$\hat{\mathbf{a}}_{\mathrm{eff},t}$", fontsize=6.8, color=STEEL, ha="left", fontweight="bold")

    ax.plot([32.0, 20.2, 20.2], [9.8, 9.8, 15.6], color=STEEL, ls="-.", lw=1.1, zorder=5)
    arrow(20.2, 13.4, 20.2, 15.6, color=STEEL, ls="-.", lw=1.1)
    ax.text(26.1, 11.1, r"$\hat{\mathbf{a}}_{\mathrm{eff},t},\,\hat{\mathbf{d}}_t$", fontsize=6.7, color=STEEL, ha="center", fontweight="bold")

    ax.plot([20.2, 14.0, 14.0], [13.2, 13.2, 27.6], color=STEEL, ls="-.", lw=0.95, zorder=2.5)
    arrow(14.0, 25.5, 14.0, 27.6, color=STEEL, ls="-.", lw=0.95)

    save_fig(fig, _FIG_DIR / "fig1_framework.pdf")
    print("Saved fig1_framework.pdf")


def make_fig2_trajectory_contrast():
    """Fig. 3 (Results): Highly Intuitive 2x3 Canonical Episode Comparison."""
    apply_paper_style()
    npz_path = _RES / "EXP-005" / "canonical_episode.npz"
    meta = _load_json(_RES / "EXP-005" / "canonical_episode_meta.json")
    d = np.load(npz_path)

    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL_W, 4.10))
    fig.subplots_adjust(hspace=0.45, wspace=0.33)

    # High-contrast, colorblind-safe trajectory palette for instant visual separation in Fig. 3
    traj_styles = {
        "cwh": {"color": COLORS["constraint"], "linestyle": "--", "linewidth": 1.45, "alpha": 0.92, "zorder": 4},
        "gs":  {"color": COLORS["rl_prior"],   "linestyle": "-.", "linewidth": 1.35, "alpha": 0.90, "zorder": 3},
        "pd":  {"color": "#94A3B8",            "linestyle": ":",  "linewidth": 1.05, "alpha": 0.85, "zorder": 2},
        "pas": {"color": COLORS["proposed"],   "linestyle": "-",  "linewidth": 2.05, "alpha": 1.00, "zorder": 6},
    }

    # (a) Full 2-D LVLH Trajectory + Magnified Hollow-Shell Inset!
    ax = axes[0, 0]
    for key, lbl in [
        ("cwh", "CWH-2Impulse (KOZ Crash)"),
        ("gs", "Glideslope (Timeout)"),
        ("pd", "CWH-PD (Timeout)"),
        ("pas", "PAS-RL (Captured)"),
    ]:
        st = traj_styles[key]
        p = d[f"{key}_p"]
        ax.plot(p[:, 1], p[:, 0], color=st["color"], ls=st["linestyle"], lw=st["linewidth"], alpha=st["alpha"], label=lbl, zorder=st["zorder"])
    # Spawn marker
    p0 = d["pas_p"][0]
    ax.scatter([p0[1]], [p0[0]], color=COLORS["text"], marker="^", s=30, zorder=7)
    ax.text(p0[1] - 115, p0[0] + 15, "Spawn\n(1.2 km)", fontsize=6.7, color=COLORS["text"], ha="right", va="top", fontweight="bold")
    ax.scatter([0], [0], color=COLORS["constraint"], marker="o", s=20, zorder=6)
    ax.set_xlabel("Along-Track $y$ (m)")
    ax.set_ylabel("Radial $x$ (m)")
    ax.set_title("(a) 2-D LVLH Path & Shell Zoom")

    # Magnified inset around 5 m KOZ / 10 m Goal!
    axins = inset_axes(ax, width="48%", height="48%", loc="lower right", borderpad=0.6)
    th = np.linspace(0, 2 * np.pi, 180)
    axins.fill(5.0 * np.cos(th), 5.0 * np.sin(th), color=COLORS["constraint"], alpha=0.22, zorder=1)
    axins.plot(5.0 * np.cos(th), 5.0 * np.sin(th), color=COLORS["constraint"], ls="--", lw=0.9)
    axins.fill(10.0 * np.cos(th), 10.0 * np.sin(th), color=COLORS["target"], alpha=0.10, zorder=0)
    axins.plot(10.0 * np.cos(th), 10.0 * np.sin(th), color=COLORS["target"], lw=0.9)
    for key in ("cwh", "pas"):
        st = traj_styles[key]
        p = d[f"{key}_p"]
        axins.plot(p[:, 1], p[:, 0], color=st["color"], ls=st["linestyle"], lw=1.45, zorder=st["zorder"])
        axins.scatter([p[-1, 1]], [p[-1, 0]], color=COLORS["constraint"] if key == "cwh" else COLORS["proposed"],
                      marker="X" if key == "cwh" else "*", s=40 if key == "pas" else 30, zorder=8)
    axins.set_xlim(-14, 14)
    axins.set_ylim(-14, 14)
    axins.set_xticks([])
    axins.set_yticks([])
    axins.text(0, -13.0, "Crash (X) / Safe (*)", ha="center", va="bottom", fontsize=5.6, color=COLORS["text"], fontweight="bold")

    # (b) Phase Portrait: Inward Closing Speed vs Range (with DT-BCBF Envelope!)
    ax = axes[0, 1]
    r_env = np.linspace(5.45, 250.0, 200)
    a_fault = meta["true_a_eff_mps2"][1] * 0.80
    v_env = np.sqrt(np.maximum(0.0, 2.0 * a_fault * (r_env - 5.45)))
    ax.fill_between(r_env, v_env, 3.5, color=COLORS["constraint"], alpha=0.09, zorder=1)
    ax.plot(r_env, v_env, color=COLORS["constraint"], ls=":", lw=1.0, label="Braking Bound")
    # Green capture box: [5, 10) m x [0, 0.5) m/s
    ax.add_patch(mpatches.Rectangle((5.0, 0.0), 5.0, 0.5, facecolor=COLORS["target"], alpha=0.25, edgecolor=COLORS["target"], lw=1.0, zorder=2))
    for key in ("pd", "gs", "cwh", "pas"):
        st = traj_styles[key]
        p, v = d[f"{key}_p"], d[f"{key}_v"]
        r = np.linalg.norm(p, axis=-1)
        v_in = np.maximum(0.0, -np.sum((p / np.maximum(r[:, None], 1e-6)) * v, axis=-1))
        ax.plot(r, v_in, color=st["color"], ls=st["linestyle"], lw=st["linewidth"], alpha=st["alpha"], zorder=st["zorder"])
    ax.set_xscale("log")
    ax.set_xlim(4.2, 1600)
    ax.set_ylim(0.0, 2.8)
    ax.axvline(5.0, color=COLORS["constraint"], ls=":", lw=0.9)
    ax.text(28, 2.35, "Unsafe Brake\nRegion", fontsize=6.9, color=COLORS["constraint"], fontweight="bold")
    ax.text(11.5, 0.12, "Goal", fontsize=6.9, color=COLORS["target"], fontweight="bold")
    ax.set_xlabel(r"Range $\|\mathbf{p}_t\|_2$ (m)")
    ax.set_ylabel(r"Closing Speed $v_{\mathrm{in}}$ (m/s)")
    ax.set_title("(b) Braking Phase Portrait")

    # (c) Online RADE Authority Identification
    ax = axes[0, 2]
    a_est = d["pas_a_est"]
    t_pas = np.arange(len(a_est))
    true_ay = meta["true_a_eff_mps2"][1]
    ax.plot(t_pas, a_est[:, 1] * 1e3, color=COLORS["proposed"], lw=1.7, label=r"$\hat{a}_{\mathrm{eff},y}$ (Faulted)")
    ax.plot(t_pas, a_est[:, 0] * 1e3, color=COLORS["secondary"], lw=1.2, ls="-.", label=r"$\hat{a}_{\mathrm{eff},x}$ (Healthy)")
    ax.axhline(true_ay * 1e3, color=COLORS["constraint"], ls="--", lw=1.1, label=r"True $a_{\mathrm{eff},y}$")
    ax.axhline(20.0, color=COLORS["classical"], ls=":", lw=1.0, label=r"Nominal $a_{\mathrm{nom}}$")
    ax.annotate("Fault ID\n(~120 s)", xy=(130, 8.8), xytext=(45, 13.5),
                fontsize=6.9, color=COLORS["proposed"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLORS["proposed"], lw=0.9))
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Authority ($\mathrm{mm/s^2}$)")
    ax.set_title("(c) RADE Online Fault ID")
    ax.set_ylim(4.0, 23.0)
    ax.legend(loc="center right", fontsize=6.8, frameon=True)

    # (d) Smoothed Thrust Norm (25-s window -> crystal-clear Bang-Coast-Bang!)
    ax = axes[1, 0]
    kern = np.ones(25) / 25.0
    ax.axvspan(380, 625, color=COLORS["target"], alpha=0.12, zorder=1)
    for key in ("gs", "cwh", "pas"):
        st = traj_styles[key]
        u_n = np.linalg.norm(d[f"{key}_u"], axis=-1)
        u_sm = np.convolve(u_n, kern, mode="same")
        ax.plot(np.arange(len(u_sm)), u_sm, color=st["color"], ls=st["linestyle"],
                lw=1.15 if key != "pas" else 1.95, alpha=0.82 if key != "pas" else 1.0, zorder=st["zorder"])
    ax.text(502, 1.58, "Zero-Thrust Coast Arc", ha="center", va="center", fontsize=6.6,
            color=COLORS["target"], fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8))
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Thrust Norm $\|\mathbf{u}_t\|_2$")
    ax.set_title("(d) Bang-Coast-Bang Profile")
    ax.set_ylim(-0.05, 1.78)

    # (e) Cumulative Propellant Mass with Direct Outcome Labels
    ax = axes[1, 1]
    for key in ("pd", "gs", "cwh", "pas"):
        st = traj_styles[key]
        fu = d[f"{key}_fuel"]
        ax.plot(np.arange(len(fu)), fu, color=st["color"], ls=st["linestyle"], lw=st["linewidth"], alpha=st["alpha"], zorder=st["zorder"])
        if key == "cwh":
            ax.scatter([len(fu) - 1], [fu[-1]], color=COLORS["constraint"], marker="X", s=32, zorder=7)
            ax.text(len(fu) - 5, fu[-1] - 0.34, "KOZ Crash", fontsize=6.5, color=COLORS["constraint"], ha="left", fontweight="bold")
        elif key == "pas":
            ax.scatter([len(fu) - 1], [fu[-1]], color=COLORS["proposed"], marker="*", s=48, zorder=7)
            ax.text(len(fu) - 25, fu[-1] + 0.14, "Captured", fontsize=6.6, color=COLORS["proposed"], ha="right", fontweight="bold")
        elif key == "gs":
            ax.text(len(fu) - 25, fu[-1] + 0.08, "Timeout", fontsize=6.4, color=COLORS["rl_prior"], ha="right", fontweight="bold")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Propellant Mass (kg)")
    ax.set_title("(e) Cumulative Fuel Usage")
    ax.set_ylim(0, 3.0)

    # (f) DT-BCBF Barrier Margin h(x_t) >= 0
    ax = axes[1, 2]
    h_val = d["pas_h"]
    t_tail = np.arange(len(h_val))
    ax.plot(t_tail, h_val, color=COLORS["proposed"], lw=1.7, label=r"$h(\mathbf{x}_t)$")
    ax.axhline(0.0, color=COLORS["constraint"], ls="--", lw=1.1, label=r"Safe boundary $h=0$")
    ax.fill_between(t_tail, -8, 0, color=COLORS["constraint"], alpha=0.14)
    ax.set_xlim(max(0, len(h_val) - 220), len(h_val))
    ax.set_ylim(-6, 65)
    ax.text(len(h_val) - 52, 34, r"$h(\mathbf{x}_t) > 0$" + "\n(Safe)", fontsize=7.0, color=COLORS["proposed"], fontweight="bold", ha="center")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Barrier $h(\mathbf{x}_t)$ (m)")
    ax.set_title("(f) DT-BCBF Invariance Margin")
    ax.legend(loc="upper right", fontsize=7.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=8.5)
    save_fig(fig, _FIG_DIR / "fig2_trajectory_contrast.pdf")
    print("Saved fig2_trajectory_contrast.pdf")


def make_fig3_raincloud_fuel():
    """Fig. 4: Signature Raincloud Propellant Distributions (Standard DR & Compound OOD)."""
    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.50), sharey=False)
    fig.subplots_adjust(wspace=0.32)

    methods = [
        ("CWH-2Imp", _RES / "EXP-002" / "cwh_two_impulse", COLORS["classical"]),
        ("CWH-PD", _RES / "EXP-002" / "cwh_compensated_pd", COLORS["rl_aux"]),
        ("Glideslope", _RES / "EXP-002" / "glideslope", COLORS["secondary"]),
        ("PAS (no RL)", _RES / "EXP-002" / "pas_no_rl", COLORS["rl_prior"]),
        ("PAS-RL", _RES / "EXP-002" / "full_seed7", COLORS["proposed"]),
    ]

    for ax, reg, title in [
        (axes[0], "standard_dr", "(a) Standard Domain Randomization ($N=512$)"),
        (axes[1], "compound_ood", "(b) Compound OOD: $J_2$ + DR + Fault + Noise ($N=512$)"),
    ]:
        labels = [m[0] for m in methods]
        colors = [m[2] for m in methods]
        arrays = [np.load(m[1] / f"eval_{reg}.npz")["fuel_kg"] for m in methods]
        draw_raincloud(ax, arrays, labels, colors, vertical=False)
        ax.set_xlabel("Propellant Mass (kg)")
        ax.set_title(title)
        ax.set_xlim(0.55, 3.15 if reg == "compound_ood" else 2.25)

    save_fig(fig, _FIG_DIR / "fig3_raincloud_fuel.pdf")
    print("Saved fig3_raincloud_fuel.pdf")


def make_fig4_robustness_sweeps():
    """Fig. 6: Fault Severity (0%-65%) & Nav Noise (0x-3x) Stress Curves."""
    apply_paper_style()
    sw = _load_json(_RES / "EXP-004" / "sweeps_summary.json")
    fs = sw["fault_sweep"]
    ns = sw["noise_sweep"]

    fault_x = [0, 20, 30, 40, 50, 60, 65]
    f_keys = [f"loss_{x}pct" for x in fault_x]
    noise_x = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    n_keys = [f"scale_{x:.1f}x" for x in noise_x]

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_W, 2.25))
    fig.subplots_adjust(wspace=0.30)

    series = [
        ("cwh_two_impulse", "CWH-2Impulse", METHOD_STYLES["classical"]),
        ("cwh_compensated_pd", "CWH-PD", METHOD_STYLES["rl_aux"]),
        ("glideslope", "Glideslope", METHOD_STYLES["secondary"]),
    ]

    ax = axes[0]
    for k, lbl, st in series:
        y = [fs[fk][k]["success_rate_pct"] for fk in f_keys]
        ax.plot(fault_x, y, label=lbl, **st)
    y_m = np.array([fs[fk]["pas_rl"]["success_mean"] for fk in f_keys])
    y_s = np.array([fs[fk]["pas_rl"]["success_std"] for fk in f_keys])
    ax.plot(fault_x, y_m, label="PAS-RL (5 seeds)", **METHOD_STYLES["proposed"])
    ax.fill_between(fault_x, y_m - y_s, np.minimum(100.0, y_m + y_s), color=COLORS["proposed"], alpha=0.16)
    ax.axvline(55, color=COLORS["constraint"], ls=":", lw=0.9)
    ax.text(56, 48, "OOD", fontsize=7.5, color=COLORS["constraint"], fontweight="bold")
    ax.set_xlabel("Single-Axis Thrust Loss (%)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(a) Fault Resilience")
    ax.set_ylim(35, 103)

    ax = axes[1]
    for k, lbl, st in series:
        y = [fs[fk][k]["koz_fail_pct"] for fk in f_keys]
        ax.plot(fault_x, y, label=lbl, **st)
    y_k = np.array([fs[fk]["pas_rl"]["koz_mean"] for fk in f_keys])
    ax.plot(fault_x, y_k, label="PAS-RL", **METHOD_STYLES["proposed"])
    ax.set_xlabel("Single-Axis Thrust Loss (%)")
    ax.set_ylabel("KOZ Violation Rate (%)")
    ax.set_title("(b) 5 m KOZ Safety")
    ax.set_ylim(-0.6, 17.5)

    ax = axes[2]
    for k, lbl, st in series:
        y = [ns[nk][k]["mean_fuel_all_kg"] for nk in n_keys]
        ax.plot(noise_x, y, label=lbl, **st)
    y_f = np.array([ns[nk]["pas_rl"]["fuel_mean"] for nk in n_keys])
    y_fs = np.array([ns[nk]["pas_rl"]["fuel_std"] for nk in n_keys])
    ax.plot(noise_x, y_f, label="PAS-RL", **METHOD_STYLES["proposed"])
    ax.fill_between(noise_x, y_f - y_fs, y_f + y_fs, color=COLORS["proposed"], alpha=0.16)
    ax.set_xlabel(r"Noise Scale ($\times$ Nominal)")
    ax.set_ylabel("Mean Propellant (kg)")
    ax.set_title("(c) Noise-Resilient Fuel")
    ax.set_ylim(0.8, 3.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, frameon=False, fontsize=8.5)
    save_fig(fig, _FIG_DIR / "fig4_robustness_sweeps.pdf")
    print("Saved fig4_robustness_sweeps.pdf")


def make_fig5_learning_ablation():
    """Fig. 5: HIGH-CONTRAST Failure-Mode Ablation Decomposition & Dual-Metric Learning."""
    apply_paper_style()
    agg = _load_json(_RES / "aggregated_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.35))
    fig.subplots_adjust(wspace=0.34)

    # (a) HIGH-CONTRAST Stacked Failure Decomposition on Thruster Fault (KOZ vs Timeout!)
    ax = axes[0]
    items = [
        ("CWH-2Imp\n(Base)", agg["classical"]["cwh_two_impulse"]["thruster_fault"]["koz_fail_pct"],
         agg["classical"]["cwh_two_impulse"]["thruster_fault"]["timeout_pct"]),
        ("w/o\nAdapt", agg["learned"]["no_adapt"]["thruster_fault"]["koz_mean"],
         agg["learned"]["no_adapt"]["thruster_fault"]["to_mean"]),
        ("w/o\nShield", agg["learned"]["no_shield"]["thruster_fault"]["koz_mean"],
         agg["learned"]["no_shield"]["thruster_fault"]["to_mean"]),
        ("PAS-RL\n(Full)", agg["learned"]["pas_rl"]["thruster_fault"]["koz_mean"],
         agg["learned"]["pas_rl"]["thruster_fault"]["to_mean"]),
    ]
    x = np.arange(len(items))
    koz_v = np.array([it[1] for it in items])
    to_v = np.array([it[2] for it in items])
    b1 = ax.bar(x, koz_v, width=0.54, color=COLORS["constraint"], edgecolor=COLORS["text"], lw=0.6, label="5 m KOZ Crash")
    b2 = ax.bar(x, to_v, width=0.54, bottom=koz_v, color=COLORS["rl_prior"], edgecolor=COLORS["text"], lw=0.6, label="Horizon Timeout")
    for xi, kz, to in zip(x, koz_v, to_v):
        tot = kz + to
        lbl = f"{tot:.2f}%\n(KOZ {kz:.2f}%)" if xi > 0 else f"{tot:.1f}%\n(KOZ {kz:.1f}%)"
        ax.text(xi, tot + 0.7, lbl, ha="center", va="bottom", fontsize=7.0,
                color=COLORS["proposed"] if xi == 3 else COLORS["text"],
                fontweight="bold" if xi == 3 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.8)
    ax.set_ylabel("Failure Rate on Thruster Fault (%)")
    ax.set_title("(a) Failure Breakdown by Component")
    ax.set_ylim(0, 34.5)
    ax.legend(loc="upper right", fontsize=7.3)

    # (b) HIGH-CONTRAST Residual RL Fuel Reduction & Control Norm Learning
    ax = axes[1]
    reg_labels = ["Nominal", "Std. DR", "Fault", "Nav.\nNoise", "Comp.\nOOD"]
    reg_keys = ["nominal", "standard_dr", "thruster_fault", "nav_noise", "compound_ood"]
    cwh_f = [agg["classical"]["cwh_two_impulse"][k]["mean_fuel_all_kg"] for k in reg_keys]
    gs_f = [agg["classical"]["glideslope"][k]["mean_fuel_all_kg"] for k in reg_keys]
    pas_f = [agg["learned"]["pas_rl"][k]["fuel_mean"] for k in reg_keys]

    x2 = np.arange(len(reg_labels))
    w = 0.25
    ax.bar(x2 - w, cwh_f, width=w, color=COLORS["classical"], edgecolor=COLORS["text"], lw=0.5, label="CWH-2Impulse")
    ax.bar(x2, gs_f, width=w, color=COLORS["secondary"], edgecolor=COLORS["text"], lw=0.5, label="Glideslope")
    bars_p = ax.bar(x2 + w, pas_f, width=w, color=COLORS["proposed"], edgecolor=COLORS["text"], lw=0.5, label="PAS-RL (5 seeds)")
    for b, pf, cf in zip(bars_p, pas_f, cwh_f):
        pct = 100.0 * (1.0 - pf / cf)
        ax.text(b.get_x() + b.get_width() / 2 + 0.04, pf + 0.07, f"-{pct:.0f}%", ha="center", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.4),
                fontsize=6.8, color=COLORS["proposed"], fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(reg_labels, fontsize=7.6)
    ax.set_ylabel("Mean Propellant Mass (kg)")
    ax.set_title("(b) Propellant Savings Across Regimes")
    ax.set_ylim(0, 2.95)
    ax.legend(loc="upper left", fontsize=7.1)

    save_fig(fig, _FIG_DIR / "fig5_learning_ablation.pdf")
    print("Saved fig5_learning_ablation.pdf")


if __name__ == "__main__":
    make_fig0_problem_geometry()
    make_fig1_framework()
    make_fig2_trajectory_contrast()
    make_fig3_raincloud_fuel()
    make_fig4_robustness_sweeps()
    make_fig5_learning_ablation()
    print("All 6 IEEE TAES vector figures generated successfully.")
