"""Shared drawing details and standardized fixed-canvas figure helpers for CMS plots.

Canonical canvas presets (all share height = 1200 px at dpi = 150):
  - single / single_cbar : (10.0, 8.0) in -> 1500 x 1200 px (5:4)
  - square               : ( 8.0, 8.0) in -> 1200 x 1200 px (1:1)
  - wide                 : (14.0, 8.0) in -> 2100 x 1200 px (7:4)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

FIG_DPI = 150
FIG_SINGLE = (10.0, 8.0)  # 1500 x 1200 px
FIG_SQUARE = (8.0, 8.0)   # 1200 x 1200 px
FIG_WIDE = (14.0, 8.0)    # 2100 x 1200 px

_PRESETS: dict[str, tuple[tuple[float, float], dict[str, float]]] = {
    "single": (FIG_SINGLE, {"left": 0.14, "right": 0.955, "bottom": 0.135, "top": 0.91}),
    "single_cbar": (FIG_SINGLE, {"left": 0.13, "right": 0.79, "bottom": 0.135, "top": 0.91}),
    "square": (FIG_SQUARE, {"left": 0.175, "right": 0.955, "bottom": 0.135, "top": 0.91}),
    "wide": (FIG_WIDE, {"left": 0.09, "right": 0.97, "bottom": 0.135, "top": 0.91}),
}


def new_figure(kind: str = "single", nrows: int = 1, ncols: int = 1, **subplot_kw):
    """Create a matplotlib figure with standardized CMS canvas size and clean margins."""
    if kind not in _PRESETS:
        raise ValueError(f"Unknown figure preset {kind!r}; expected one of {tuple(_PRESETS)}")
    figsize, margins = _PRESETS[kind]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **subplot_kw)
    fig.subplots_adjust(**margins)
    return fig, axes


def fit_figure_margins(fig, pad_in: float = 0.14) -> None:
    """Nudge axes positions inward if any artist overflows the fixed canvas (zero clipping, exact px)."""
    if not fig.axes:
        return
    w_in, h_in = fig.get_size_inches()
    px, py = pad_in / w_in, pad_in / h_in
    for _ in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tb = fig.get_tightbbox(renderer)
        if tb is None:
            return
        bx0, by0, bx1, by1 = tb.x0 / w_in, tb.y0 / h_in, tb.x1 / w_in, tb.y1 / h_in
        over_l = max(0.0, px - bx0)
        over_r = max(0.0, bx1 - (1.0 - px))
        over_b = max(0.0, py - by0)
        over_t = max(0.0, by1 - (1.0 - py))
        if max(over_l, over_r, over_b, over_t) <= 0.002:
            return
        src_x0, src_x1 = min(bx0, px), max(bx1, 1.0 - px)
        src_y0, src_y1 = min(by0, py), max(by1, 1.0 - py)
        sx = (1.0 - 2.0 * px) / max(src_x1 - src_x0, 1e-3)
        sy = (1.0 - 2.0 * py) / max(src_y1 - src_y0, 1e-3)
        for ax in fig.axes:
            pos = ax.get_position()
            ax.set_position([
                px + (pos.x0 - src_x0) * sx,
                py + (pos.y0 - src_y0) * sy,
                pos.width * sx,
                pos.height * sy,
            ])


def save_figure(fig, path: str | Path, *, dpi: int = FIG_DPI, pad_in: float = 0.14, close: bool = True) -> Path:
    """Save figure at exact fixed pixel dimensions (no bbox_inches='tight' drift, zero label clipping)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fit_figure_margins(fig, pad_in=pad_in)
    fig.savefig(out, dpi=dpi)
    if close:
        plt.close(fig)
    return out


def color_scale(ax, image, label, ticks=None):
    """Draw a slide-style colorbar in the plot's single Axes."""
    x, width = 1.06, 0.045
    maximum = image.norm.vmax
    if ticks is None:
        ticks = MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10]).tick_values(0, maximum)
    ticks = np.asarray(ticks)
    ticks = ticks[ticks <= maximum + 1e-12]
    step = ticks[1] - ticks[0]
    decimals = max(1, int(np.ceil(-np.log10(step))))

    ax.imshow(np.linspace(0, 1, 256)[:, None], extent=(x, x + width, 0, 1),
              transform=ax.transAxes, cmap=image.cmap, vmin=0, vmax=1,
              interpolation="nearest", aspect="auto", origin="lower", clip_on=False)
    ax.add_patch(Rectangle((x, 0), width, 1, transform=ax.transAxes,
                           fill=False, clip_on=False, edgecolor="black", lw=1))
    for value in np.arange(0, maximum + step / 100, step / 5):
        y = value / maximum
        ax.plot((x + width - 0.006, x + width), (y, y), color="black", lw=0.6,
                transform=ax.transAxes, clip_on=False)
    for value in ticks:
        y = value / maximum
        ax.plot((x + width - 0.012, x + width), (y, y), color="black", lw=0.8,
                transform=ax.transAxes, clip_on=False)
        ax.text(x + width + 0.007, y, f"{value:.{decimals}f}", va="center",
                transform=ax.transAxes, fontsize=plt.rcParams["ytick.labelsize"])
    ax.text(1.20, 0.5, label, rotation=90, va="center",
            transform=ax.transAxes, fontsize=plt.rcParams["axes.labelsize"])


def format_cms_llabel(cms_label: str = "Private Work", *, data: bool = False, phase2: bool = False) -> str:
    """Resolve italic CMS left label ('Phase 2 Simulation Private Work' for Phase 2 MC)."""
    if cms_label.startswith(("Phase 2", "Simulation")):
        return cms_label
    if data:
        return cms_label
    if phase2:
        return f"Phase 2 Simulation {cms_label}".strip()
    return f"Simulation {cms_label}".strip()


def apply_cms_label(
    ax,
    cms_label: str = "Private Work",
    *,
    data: bool = False,
    phase2: bool = False,
    com: float | None = None,
    rlabel: str | None = None,
    fontsize: int | None = None,
) -> None:
    """Apply standardized CMS label with automatic sizing so 'Phase 2 Simulation' never clips."""
    import mplhep as hep

    llabel = format_cms_llabel(cms_label, data=data, phase2=phase2)
    is_long = llabel.startswith("Phase 2")
    w_in = float(ax.figure.get_size_inches()[0])
    if fontsize is None:
        if w_in <= 8.5:
            fontsize = 18 if is_long else 20
        else:
            fontsize = 21 if is_long else 24
    elif is_long:
        cap = 18 if w_in <= 8.5 else (20 if rlabel == "" else 21)
        fontsize = min(fontsize, cap)
    kwargs: dict = {"llabel": llabel, "ax": ax, "fontsize": fontsize}
    if rlabel is not None:
        kwargs["rlabel"] = rlabel
    elif com is not None:
        kwargs["com"] = com
    hep.cms.label(**kwargs)
