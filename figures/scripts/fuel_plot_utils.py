#!/usr/bin/env python3
"""Shared Times-metric font registration (TeX Gyre Termes), SCI Rose-Slate palette,
and SpbNet (Nat. Commun. 2026) 1:1 box+outlier-scatter panel primitive for all Fuel figures.
"""
from pathlib import Path
import numpy as np
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

class _PlotDefaults:
    @staticmethod
    def default_colormap(diverging=False):
        anchors = ['#6A90B0', '#A4BED1', '#FFF0C4', '#F4C8AE', '#D67E7D', '#B8525A']
        if diverging:
            stops = [(0.00, anchors[0]), (0.25, anchors[1]), (0.50, anchors[2]),
                     (0.67, anchors[3]), (0.84, anchors[4]), (1.00, anchors[5])]
            return LinearSegmentedColormap.from_list("sci_rose_slate_div", stops)
        return LinearSegmentedColormap.from_list("sci_rose_slate", anchors)


fs = _PlotDefaults()


def setup_fuel_style():
    installed = {item.name for item in fm.fontManager.ttflist}
    font_name = next(f for f in ("Times New Roman", "TeX Gyre Termes", "DejaVu Serif")
                     if f in installed)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [font_name, "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.unicode_minus": False,
    })
    return font_name


def save_fuel_fig(fig, png_path, font_name, also_pdf=True):
    path = Path(png_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, facecolor="white")
    if also_pdf:
        fig.savefig(path.with_suffix(".pdf"), facecolor="white")


def fmt_mae(v: float) -> str:
    if v >= 100:
        return f'{v:.0f}'
    if v >= 10:
        return f'{v:.1f}'
    if v >= 1.0:
        return f'{v:.2f}'
    return f'{v:.3f}'


def draw_spbnet_box_panel(
    ax,
    err_lists,
    colors,
    ylabel,
    unit_str='',
    xlabels=None,
    show_xticks=False,
    rng=None,
    clip_pct=98.5,
    mae_override=None,
    ymax_override=None,
):
    """1:1 visual grammar of SpbNet (Nat. Commun. 2026) Fig. 3 / Fig. 4c-e / Fig. 6c:
    crisp linear-scale boxplots + jittered outlier circles + MAE numbers neatly across the top.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(err_lists)
    clean_arrs = []
    maes = []
    upper_caps = []
    for idx, arr in enumerate(err_lists):
        a = np.asarray(arr, dtype=float)
        a = np.abs(a[np.isfinite(a)])
        clean_arrs.append(a)
        m = float(mae_override[idx]) if (mae_override is not None and mae_override[idx] is not None) else float(np.mean(a))
        maes.append(m)
        if len(a) > 0:
            upper_caps.append(float(np.percentile(a, clip_pct)))
        else:
            upper_caps.append(1.0)

    ymax_data = max(upper_caps) if upper_caps else 1.0
    if ymax_override is not None:
        ymax = float(ymax_override)
    else:
        # Ensure whiskers never collide with top MAE row while keeping scale tight
        hi_vals = []
        for a in clean_arrs:
            if len(a) > 0:
                q25, q75 = np.percentile(a, [25, 75])
                hi_vals.append(min(float(a.max()), q75 + 1.5 * (q75 - q25)))
        max_hi = max(hi_vals) if hi_vals else ymax_data
        ymax = max(ymax_data * 1.10, min(max_hi * 1.06, ymax_data * 1.35), 1e-4)

    positions = np.arange(n)
    bw = 0.44
    for i, (a, col) in enumerate(zip(clean_arrs, colors)):
        if len(a) == 0:
            continue
        q25, q50, q75 = np.percentile(a, [25, 50, 75])
        iqr = q75 - q25
        lo = max(float(a.min()), q25 - 1.5 * iqr)
        hi = min(float(a.max()), q75 + 1.5 * iqr)

        # Box
        rect = plt.Rectangle(
            (i - bw / 2, q25), bw, max(q75 - q25, ymax * 0.008),
            facecolor=col, edgecolor='#000000', linewidth=0.55, alpha=0.88, zorder=3,
        )
        ax.add_patch(rect)
        # Median line (thick black, SpbNet signature)
        ax.plot([i - bw / 2, i + bw / 2], [q50, q50], color='#000000', lw=1.15, zorder=4)
        # Whiskers + caps (clip whisker display cleanly below MAE band if extreme)
        hi_disp = min(hi, ymax * 0.99)
        ax.plot([i, i], [lo, q25], color='#000000', lw=0.55, zorder=2)
        ax.plot([i, i], [q75, hi_disp], color='#000000', lw=0.55, zorder=2)
        ax.plot([i - bw * 0.28, i + bw * 0.28], [lo, lo], color='#000000', lw=0.55, zorder=2)
        ax.plot([i - bw * 0.28, i + bw * 0.28], [hi_disp, hi_disp], color='#000000', lw=0.55, zorder=2)

        # Jittered outlier dots above upper whisker (up to ymax * 0.98)
        outs = a[(a > hi_disp) & (a <= ymax * 0.98)]
        if len(outs) > 85:
            outs = rng.choice(outs, size=85, replace=False)
        if len(outs) > 0:
            jit = rng.uniform(-bw * 0.22, bw * 0.22, size=len(outs))
            ax.scatter(
                i + jit, outs, s=9.0, facecolor=col, edgecolor='#000000',
                linewidths=0.35, alpha=0.85, zorder=3, rasterized=False,
            )

        # MAE printed cleanly across top row (SpbNet Fig. 3/4/6 signature)
        ax.text(i, ymax * 1.07, fmt_mae(maes[i]), ha='center', va='bottom', fontsize=5.9)

    ax.set_xlim(-0.58, n - 0.42)
    ax.set_ylim(-ymax * 0.04, ymax * 1.24)
    ax.set_ylabel(ylabel, labelpad=2.5)
    ax.set_xticks(positions)
    if show_xticks and xlabels is not None:
        ax.set_xticklabels(xlabels, rotation=32, ha='right', fontsize=6.0)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis='x', length=0)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, prune='upper'))
    if unit_str:
        ax.text(0.0, 1.02, unit_str, transform=ax.transAxes, ha='left', va='bottom', fontsize=5.9)
