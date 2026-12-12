"""Unified Archival Aerospace Journal academic plotting style for the AerospaceRL paper series.

Usage:
    from paper_style import (
        apply_paper_style,
        COLORS,
        METHOD_STYLES,
        SINGLE_COL_W,
        DOUBLE_COL_W,
        save_fig,
    )

    apply_paper_style()
"""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# Official Archival Aerospace Journal column widths (inches)
SINGLE_COL_W = 3.45
DOUBLE_COL_W = 7.10

# Mandatory AerospaceRL Archival Aerospace Journal palette (colorblind-safe, grayscale-distinct)
COLORS = {
    "proposed": "#163A5F",      # Deep aerospace navy (primary / proposed method)
    "classical": "#52606D",     # Cool slate gray (primary classical GNC baseline)
    "secondary": "#3A7288",     # Muted steel-teal (secondary classical / Glideslope)
    "rl_prior": "#B87A35",      # Muted ochre (ablation / timeout / prior variant)
    "rl_scratch": "#6A5E8A",    # Muted slate-violet (PPO scratch baseline)
    "rl_aux": "#557CA8",        # Muted steel blue (CWH-PD / auxiliary variant)
    "constraint": "#A8383B",    # Desaturated crimson (KOZ constraint / violation)
    "target": "#3E6F5E",        # Desaturated pine-slate (capture shell / coast arc)
    "grid": "#E2E8F0",          # Subtle cool gray (gridlines)
    "text": "#1F2933",          # Dark charcoal (axes, spines, labels)
    "bg": "#FFFFFF",            # Pure white background
    "panel_bg": "#F8FAFC",      # Subtle light tint for diagram boxes only
}

# Canonical role-locked curve styles (same method = same color + linestyle + marker)
METHOD_STYLES = {
    "proposed": {
        "color": COLORS["proposed"],
        "linestyle": "-",
        "linewidth": 1.8,
        "marker": "o",
        "markersize": 3.8,
        "zorder": 5,
    },
    "classical": {
        "color": COLORS["classical"],
        "linestyle": "--",
        "linewidth": 1.35,
        "marker": "s",
        "markersize": 3.4,
        "zorder": 3,
    },
    "secondary": {
        "color": COLORS["secondary"],
        "linestyle": "-.",
        "linewidth": 1.35,
        "marker": "^",
        "markersize": 3.6,
        "zorder": 3,
    },
    "rl_prior": {
        "color": COLORS["rl_prior"],
        "linestyle": (0, (3, 1.5)),
        "linewidth": 1.35,
        "marker": "D",
        "markersize": 3.3,
        "zorder": 4,
    },
    "rl_scratch": {
        "color": COLORS["rl_scratch"],
        "linestyle": ":",
        "linewidth": 1.35,
        "marker": "v",
        "markersize": 3.5,
        "zorder": 2,
    },
    "rl_aux": {
        "color": COLORS["rl_aux"],
        "linestyle": (0, (5, 2, 1, 2)),
        "linewidth": 1.25,
        "marker": "P",
        "markersize": 3.5,
        "zorder": 2,
    },
    "constraint": {
        "color": COLORS["constraint"],
        "linestyle": "--",
        "linewidth": 1.1,
        "zorder": 4,
    },
    "target": {
        "color": COLORS["target"],
        "linestyle": "-",
        "linewidth": 1.1,
        "zorder": 2,
    },
}


def apply_paper_style() -> None:
    """Apply the unified Archival Aerospace Journal scholarly matplotlib rcParams."""
    mpl.rcParams.update(
        {
            # Typography: strictly Times New Roman + STIX math, visually matched
            # to Archival Aerospace Journal 10 pt body text when drawn at 1:1 column width
            # (SINGLE_COL_W = 3.45 in or DOUBLE_COL_W = 7.10 in).
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.titlesize": 10.0,
            # Axes, spines, ticks, grid
            "figure.facecolor": COLORS["bg"],
            "axes.facecolor": COLORS["bg"],
            "axes.edgecolor": COLORS["text"],
            "axes.linewidth": 0.75,
            "axes.labelcolor": COLORS["text"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "grid.alpha": 0.75,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            # Lines & legends
            "lines.linewidth": 1.4,
            "lines.markersize": 3.6,
            "legend.frameon": True,
            "legend.facecolor": COLORS["bg"],
            "legend.edgecolor": COLORS["grid"],
            "legend.framealpha": 0.92,
            "legend.borderpad": 0.35,
            "legend.handlelength": 2.0,
            # Vector PDF font embedding (Type 42 TrueType)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def save_fig(fig: plt.Figure, out_path: str | Path, also_png: bool = False) -> None:
    """Save figure as vector PDF (and optional 300-dpi PNG preview)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = p.with_suffix(".pdf")
    fig.savefig(pdf_path, format="pdf")
    if also_png:
        fig.savefig(p.with_suffix(".png"), format="png", dpi=300)


def draw_raincloud(
    ax: plt.Axes,
    data_list: list,
    labels: list[str],
    colors: list[str],
    *,
    vertical: bool = True,
    width: float = 0.56,
    seed: int = 42,
    scatter_size: float = 8.0,
    scatter_alpha: float = 0.42,
    violin_alpha: float = 0.28,
    max_points: int = 256,
) -> None:
    """Draw a publication-grade half-violin + jittered scatter + IQR/median raincloud plot.

    Follows the unified Archival Aerospace Journal AerospaceRL visual identity:
    - Left/top half: smooth KDE half-violin with restrained fill and crisp border
    - Right/bottom half: deterministic jittered individual episode scatter points
    - Center: dark IQR bar [Q25, Q75] + white-filled median marker
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    positions = np.arange(len(data_list), dtype=float)

    for idx, (raw, color) in enumerate(zip(data_list, colors)):
        arr = np.asarray(raw, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        pos = positions[idx]

        # 1. Half-violin (KDE) on the negative offset side
        if arr.size >= 3 and np.std(arr) > 1e-12:
            vp = ax.violinplot(
                [arr],
                positions=[pos],
                vert=vertical,
                widths=width,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            body = vp["bodies"][0]
            verts = body.get_paths()[0].vertices
            if vertical:
                verts[:, 0] = np.minimum(verts[:, 0], pos)
            else:
                verts[:, 1] = np.maximum(verts[:, 1], pos)
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_linewidth(0.9)
            body.set_alpha(violin_alpha)
            body.set_zorder(2)

        # 2. Deterministic jittered scatter on the positive offset side
        pts = arr
        if pts.size > max_points:
            pts = rng.choice(pts, size=max_points, replace=False)
        jitter = rng.uniform(0.06, width * 0.46, size=pts.size)
        if vertical:
            ax.scatter(
                pos + jitter,
                pts,
                s=scatter_size,
                color=color,
                alpha=scatter_alpha,
                edgecolors="none",
                zorder=3,
                rasterized=(pts.size > 120),
            )
        else:
            ax.scatter(
                pts,
                pos - jitter,
                s=scatter_size,
                color=color,
                alpha=scatter_alpha,
                edgecolors="none",
                zorder=3,
                rasterized=(pts.size > 120),
            )

        # 3. IQR whisker [Q25, Q75] + white-centered median dot
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        if vertical:
            ax.plot([pos, pos], [q25, q75], color=COLORS["text"], lw=2.0, solid_capstyle="round", zorder=4)
            ax.scatter([pos], [med], s=22, facecolor=COLORS["bg"], edgecolor=color, lw=1.3, zorder=5)
        else:
            ax.plot([q25, q75], [pos, pos], color=COLORS["text"], lw=2.0, solid_capstyle="round", zorder=4)
            ax.scatter([med], [pos], s=22, facecolor=COLORS["bg"], edgecolor=color, lw=1.3, zorder=5)

    if vertical:
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.55, len(data_list) - 0.45)
    else:
        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        ax.set_ylim(-0.55, len(data_list) - 0.45)
