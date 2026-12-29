#!/usr/bin/env python3
"""Fig. S3 & Fig. S4 (1:1 Visual Twins of Base Paper SpbNet Fig. 2 & Fig. 5):
- Fig. S3: Frozen Unified (0.41M) 128-D representation linear decodability (200-draw paired family
           bootstrap violins for R2 & Pearson r across 6 physical targets) + 5,396-crystal 2D t-SNE
           manifolds colored by Void Fraction (c) and CO2 Isosteric Heat Qst (d).
- Fig. S4: Matched nested-budget data-efficiency scaling (n_train = 500, 1,000, 2,000, 4,996 on fixed
           200-val / 200-eval 12-family hMOF split) comparing Unified (0.41M), Phys (0.07M),
           SpbNet (153M), and LightGBM on CO2 uptake MAE (a) and N2 uptake MAE (b).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuel_plot_utils import setup_fuel_style, save_fuel_fig, fs

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'reproduced'

C_GREY = '#C8D1D7'
C_GREY_D = '#7B8D9C'
C_SLATE = '#5882A6'
C_SAGE = '#5E9680'
C_ROSE = '#D67E7D'
C_CRIMSON = '#B8525A'
C_INK = '#162830'


def draw_s3_violin(ax, group_vals, colors, xlabels, ylabel, ylim):
    """Exact 1:1 visual echo of Base SpbNet Fig. 2a-b white-circle median violins."""
    parts = ax.violinplot(
        group_vals, positions=np.arange(len(group_vals)),
        showmeans=False, showmedians=False, showextrema=False, widths=0.72,
    )
    for idx, body in enumerate(parts['bodies']):
        body.set_facecolor(colors[idx % len(colors)])
        body.set_edgecolor('#000000')
        body.set_linewidth(0.65)
        body.set_alpha(0.86)
    for idx, vals in enumerate(group_vals):
        v = np.asarray(vals, dtype=float)
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        ax.plot([idx, idx], [q25, q75], color='#000000', lw=1.7, zorder=4)
        ax.scatter([idx], [q50], s=44, facecolor='#FFFFFF', edgecolor='#000000', lw=0.85, zorder=5)
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=28, ha='right', fontsize=6.4)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, labelpad=3.0)
    ax.yaxis.grid(True, linestyle='--', linewidth=0.45, color='#CBD5E1', alpha=0.88)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#000000')
        sp.set_linewidth(0.75)


def plot_s3(font_name):
    bp = pd.read_csv(ROOT / 'data_summary/replay/si_probe_boot.csv.xz')
    ts = pd.read_csv(ROOT / 'data_summary/replay/si_tsne_coords.csv.xz')
    cmap = fs.default_colormap(diverging=False)

    # Match Base SpbNet Fig. 2 exact aspect ratio (1.171) for <=5% AR QA pass
    fig = plt.figure(figsize=(7.3, 6.75), dpi=300)
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.88, 1.15], hspace=0.32)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.26)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.14)

    targets = [
        ('void_fraction', 'VF'),
        ('surface_area_m2g', 'ASA$_g$'),
        ('CO2_heat_0.1', 'CO$_2$ $Q_{\\mathrm{st}}$'),
        ('lcd', 'LCD'),
        ('pld', 'PLD'),
        ('surface_area_m2cm3', 'ASA$_v$'),
    ]
    v_cols = [C_GREY, C_SLATE, C_ROSE, C_SAGE, '#8FAFC4', C_CRIMSON]

    # Panel a: R2 score violins (200 paired family bootstrap resamples)
    ax_a = fig.add_subplot(top_gs[0, 0])
    r2_groups = [bp[bp['target'] == t]['r2'].values for t, _ in targets]
    draw_s3_violin(ax_a, r2_groups, v_cols, [x[1] for x in targets], '$R^2$ score', (0.50, 1.03))
    ax_a.text(-0.18, 1.05, 'a', transform=ax_a.transAxes, fontsize=10, fontweight='bold')

    # Panel b: Pearson r violins
    ax_b = fig.add_subplot(top_gs[0, 1])
    pr_groups = [bp[bp['target'] == t]['pearson_r'].values for t, _ in targets]
    draw_s3_violin(ax_b, pr_groups, v_cols, [x[1] for x in targets], 'Pearson $r$', (0.78, 1.02))
    ax_b.text(-0.18, 1.05, 'b', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

    # Bottom row (c & d): 5,396-crystal 2D t-SNE manifolds (borderless circular clouds + side colorbars)
    tx = ts['tsne_x'].values
    ty = ts['tsne_y'].values

    # Panel c: colored by Void Fraction (VF)
    ax_c = fig.add_subplot(bot_gs[0, 0])
    vf = ts['void_fraction'].values
    ord_c = np.argsort(vf)
    sc_c = ax_c.scatter(
        tx[ord_c], ty[ord_c], c=np.clip(vf[ord_c], 0.2, 0.9), cmap=cmap, vmin=0.2, vmax=0.9,
        s=7.8, alpha=0.85, edgecolors='none', rasterized=True,
    )
    ax_c.set_aspect('equal', adjustable='datalim')
    ax_c.axis('off')
    cb_c = fig.colorbar(sc_c, ax=ax_c, pad=0.02, fraction=0.046, shrink=0.86)
    cb_c.set_label('Void fraction', fontsize=6.8)
    cb_c.ax.tick_params(labelsize=6.1)
    ax_c.text(-0.08, 1.02, 'c', transform=ax_c.transAxes, fontsize=10, fontweight='bold')

    # Panel d: colored by CO2 Isosteric Heat Qst (0.1 bar, kJ mol-1)
    ax_d = fig.add_subplot(bot_gs[0, 1])
    qst = ts['CO2_heat_0.1'].values
    fin = np.isfinite(qst)
    ord_d = np.argsort(qst[fin])
    sc_d = ax_d.scatter(
        tx[fin][ord_d], ty[fin][ord_d], c=np.clip(qst[fin][ord_d], 15.0, 45.0),
        cmap=cmap, vmin=15.0, vmax=45.0, s=7.8, alpha=0.85, edgecolors='none', rasterized=True,
    )
    ax_d.set_aspect('equal', adjustable='datalim')
    ax_d.axis('off')
    cb_d = fig.colorbar(sc_d, ax=ax_d, pad=0.02, fraction=0.046, shrink=0.86)
    cb_d.set_label('CO$_2$ $Q_{\\mathrm{st}}$ (kJ mol$^{-1}$)', fontsize=6.8)
    cb_d.ax.tick_params(labelsize=6.1)
    ax_d.text(-0.08, 1.02, 'd', transform=ax_d.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'FigS1_Representation_tSNE.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK FigS3 (Base Fig. 2 1:1 twin):", out_png)


def plot_s4(font_name):
    sc = pd.read_csv(ROOT / 'data_summary/data_scaling_metrics.csv')
    matched = sc[sc['scope'] == 'matched'].copy()
    ctx_u = sc[(sc['scope'] == 'context_only') & (sc['model'] == 'unified')].iloc[0]

    # Match Base SpbNet Fig. 5 exact wide aspect ratio (~2.98)
    fig = plt.figure(figsize=(8.0, 2.70), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.08, right=0.80, top=0.90, bottom=0.19, wspace=0.30)

    xs_raw = [500, 1000, 2000, 4996]
    xs_pos = np.arange(len(xs_raw))
    x_lbls = ['0.5k', '1k', '2k', '5k']

    # Exact visual hierarchy echoing Base SpbNet Fig. 5 (our Unified crimson square curve on bottom!)
    series = [
        ('unified',   'Unified (0.41M)', C_CRIMSON, 's', 5.6, '-',  1.65, 5),
        ('phys',      'Phys (0.07M)',    C_SAGE,    'o', 5.2, '-',  1.45, 4),
        ('spb_multi', 'SpbNet (153M)',   C_SLATE,   'D', 5.2, '-',  1.45, 4),
        ('lightgbm',  'LightGBM',        C_GREY_D,  '^', 5.2, '-',  1.35, 3),
    ]

    panels = [
        (0, 'a', 'CO2_q_mae', 'CO$_2$ MAE (mol kg$^{-1}$)', (0.18, 0.80)),
        (1, 'b', 'N2_q_mae',  'N$_2$ MAE (mol kg$^{-1}$)',  (0.018, 0.066)),
    ]

    handles, labels = [], []
    for idx, ltr, col_k, ylbl, ylim in panels:
        ax = fig.add_subplot(gs[0, idx])
        for mod, lbl, ch, mk, ms, ls, lw, zo in series:
            sub = matched[matched['model'] == mod].set_index('n_train')
            ys = [float(sub.loc[n, col_k]) for n in xs_raw]
            line, = ax.plot(
                xs_pos, ys, color=ch, lw=lw, ls=ls, marker=mk, ms=ms,
                markerfacecolor=ch, markeredgecolor='#000000', markeredgewidth=0.55,
                label=lbl, zorder=zo,
            )
            if idx == 0:
                handles.append(line)
                labels.append(lbl)
        # Full-library Unified (98k) horizontal reference line
        ref_y = float(ctx_u[col_k])
        ref_l = ax.axhline(ref_y, color=C_CRIMSON, ls='--', lw=1.0, alpha=0.75, zorder=2, label='Unified (98k)')
        if idx == 0:
            handles.append(ref_l)
            labels.append('Unified (98k)')

        ax.set_xticks(xs_pos)
        ax.set_xticklabels(x_lbls)
        ax.set_xlim(-0.22, 3.22)
        ax.set_ylim(*ylim)
        ax.set_xlabel('Training size')
        ax.set_ylabel(ylbl, labelpad=3.0)
        ax.yaxis.grid(True, linestyle='--', linewidth=0.38, color='#CBD5E1', alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color('#000000')
            sp.set_linewidth(0.75)
        ax.text(-0.20, 1.05, ltr, transform=ax.transAxes, fontsize=10, fontweight='bold')

    fig.legend(
        handles, labels, loc='center left', bbox_to_anchor=(0.815, 0.54),
        frameon=False, fontsize=6.8, handlelength=2.0, labelspacing=0.65,
    )

    out_png = OUT_DIR / 'FigS2_Data_Scaling.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK FigS4 (Base Fig. 5 1:1 twin):", out_png)


def main():
    font_name = setup_fuel_style()
    plot_s3(font_name)
    plot_s4(font_name)


if __name__ == '__main__':
    main()
