#!/usr/bin/env python3
"""Fig. 2: Multi-Benchmark Adsorption Error Distributions & One-Shot Blind Confirmation.
1:1 visual inheritance of Base paper (SpbNet, Nat. Commun. 2026) Fig. 3 multi-panel error boxplot+outlier grid,
upgraded with polar hMOF dual-heat evaluation, 277-crystal blind confirmation, and parameter-efficiency Pareto.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuel_plot_utils import setup_fuel_style, save_fuel_fig, draw_spbnet_box_panel

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'reproduced'

# Harmonized SCI Rose-Slate palette echoing SpbNet's calm desaturated progression
C_LGBM = '#C8D1D7'      # Cool light grey
C_SPB = '#5882A6'       # Cool slate-blue (Base 153M SpbNet)
C_GEO = '#5E9680'       # Calm sage-jade (PoreCavNet-Geo)
C_U4996 = '#D67E7D'     # Dusty rose-pink (Unified 4.9k)
C_UNIF = '#B8525A'      # SCI Muted crimson-rose (Unified full)
C_INK = '#162830'


def main():
    font_name = setup_fuel_style()
    rng = np.random.default_rng(2026)

    core_al = pd.read_csv(ROOT / 'data_summary/replay/core.csv.xz')
    c12 = pd.read_csv(ROOT / 'data_summary/replay/core_12.csv.xz')
    hmof_al = pd.read_csv(ROOT / 'data_summary/replay/hmof.csv.xz')
    blind_al = pd.read_csv(ROOT / 'data_summary/replay/scored_errors.csv.xz')
    blind_m = pd.read_csv(ROOT / 'data_summary/blind_277_metrics.csv')

    # Match SpbNet Fig. 3 exact aspect ratio (~1.26) for <=5% AR QA pass
    fig = plt.figure(figsize=(8.2, 6.15), dpi=300)
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.58, wspace=0.45)

    # -----------------------------------------------------------------------
    # Row 0 (a): CoREMOF 5-Fold Zero-Leakage OOF (3 panels) + (d): Parameter Pareto (4th col)
    # -----------------------------------------------------------------------
    core_specs = [
        ('C3', 'C$_3$ $S_\\infty$', '', core_al[core_al['task'] == 'c3h6c3h8coremof'], 97.5),
        ('CH4', 'CH$_4$ uptake', 'mol kg$^{-1}$', core_al[(core_al['task'] == 'ch4n2') & (core_al['target'].str.startswith('CH4'))], 97.5),
        ('N2', 'N$_2$ uptake', 'mol kg$^{-1}$', core_al[(core_al['task'] == 'ch4n2') & (core_al['target'].str.startswith('N2'))], 97.5),
    ]
    core_cols = ['lightgbm', 'spb_multi', 'geo', 'unified_seed1']
    core_colors = [C_LGBM, C_SPB, C_GEO, C_UNIF]
    core_lbls = ['LightGBM', 'SpbNet', 'Geo', 'Unified']
    c12_mae = c12[c12['metric'] == 'mae'].set_index('gas')

    for ci, (gkey, ylbl, unit, sub, cpct) in enumerate(core_specs):
        ax = fig.add_subplot(gs[0, ci])
        errs = [np.abs(sub[c].values - sub['truth'].values) for c in core_cols]
        maes = [float(c12_mae.loc[gkey, c]) for c in core_cols]
        draw_spbnet_box_panel(
            ax, errs, core_colors, ylabel=ylbl, unit_str=unit,
            xlabels=core_lbls, show_xticks=True, rng=rng, clip_pct=cpct, mae_override=maes,
        )
        if ci == 0:
            ax.text(-0.36, 1.12, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')

    # Panel d (top-right): Parameter Efficiency Pareto (165-373x lighter, single-run consistent)
    ax_d = fig.add_subplot(gs[0, 3])
    r2_sub = c12[c12['metric'] == 'r2']
    pts = [
        ('SpbNet', 153.34, float(r2_sub['spb_multi'].mean()), C_SPB, 'o', (-6, 10)),
        ('Geo', 7.59, float(r2_sub['geo'].mean()), C_GEO, 's', (-8, 0)),
        ('Unified', 0.584, float(r2_sub['unified_seed1'].mean()), C_UNIF, 'D', (8, 2)),
        ('Phys', 0.086, float(r2_sub['phys_seed1'].mean()), C_INK, '^', (0, -11)),
    ]
    ax_d.plot([0.086, 0.584], [float(r2_sub['phys_seed1'].mean()), float(r2_sub['unified_seed1'].mean())],
              color=C_UNIF, lw=0.85, ls='--', alpha=0.7, zorder=2)
    for nm, pm, rv, ch, mk, (dx, dy) in pts:
        ax_d.scatter([pm], [rv], s=36 if nm != 'Unified' else 48, marker=mk,
                     facecolor=ch, edgecolor='#000000', lw=0.6, zorder=4)
        ax_d.annotate(nm, (pm, rv), xytext=(dx, dy), textcoords='offset points',
                      fontsize=5.9, ha='center' if dx == 0 else ('right' if dx < 0 else 'left'), va='center')
    ax_d.annotate('165–373×', xy=(0.8, 0.94), xytext=(22.0, 0.85),
                  arrowprops=dict(arrowstyle='->', color='#000000', lw=0.65), fontsize=5.8, ha='center')
    ax_d.set_xscale('log')
    ax_d.set_xlim(0.03, 500)
    ax_d.set_ylim(0.58, 1.03)
    ax_d.set_xlabel('Parameters (M)', labelpad=2)
    ax_d.set_ylabel('Mean $R^2$', labelpad=2)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.grid(True, linestyle='--', linewidth=0.3, color='#CBD5E1', alpha=0.8)
    ax_d.text(-0.36, 1.12, 'd', transform=ax_d.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Row 1 (b): Independent hMOF Holdout (200 crystals, 12 unseen families)
    # -----------------------------------------------------------------------
    hmof_specs = [
        ('CO$_2$ uptake', 'mol kg$^{-1}$', hmof_al[hmof_al['task'].str.startswith('CO2_q_')], 96.5),
        ('N$_2$ uptake', 'mol kg$^{-1}$', hmof_al[hmof_al['task'].str.startswith('N2_q_')], 97.0),
        ('CO$_2$ heat', 'kJ mol$^{-1}$', hmof_al[hmof_al['task'].str.startswith('CO2_heat_')], 97.5),
        ('N$_2$ heat', 'kJ mol$^{-1}$', hmof_al[hmof_al['task'].str.startswith('N2_heat_')], 97.5),
    ]
    h_cols = ['spb_multi', 'phys_4996', 'unified_4996', 'unified_97862']
    h_colors = [C_SPB, C_GEO, C_U4996, C_UNIF]
    h_lbls = ['SpbNet', 'Phys', 'Unif-4.9k', 'Unif-98k']

    for ci, (ylbl, unit, sub, cpct) in enumerate(hmof_specs):
        ax = fig.add_subplot(gs[1, ci])
        errs = [np.abs(sub[c].values - sub['truth'].values) for c in h_cols]
        draw_spbnet_box_panel(
            ax, errs, h_colors, ylabel=ylbl, unit_str=unit,
            xlabels=h_lbls, show_xticks=True, rng=rng, clip_pct=cpct,
        )
        if ci == 0:
            ax.text(-0.36, 1.12, 'b', transform=ax.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Row 2 (c): One-Shot Blind Confirmation (277 crystals / 236 unseen families)
    # -----------------------------------------------------------------------
    blind_specs = [
        ('hmof', 'CO2_q', 'Blind CO$_2$', 'mol kg$^{-1}$', ['lightgbm', 'spb_multi', 'unified_4996', 'unified_97862'],
         [C_LGBM, C_SPB, C_U4996, C_UNIF], ['LightGBM', 'SpbNet', 'Unif-4.9k', 'Unif-98k']),
        ('hmof', 'N2_q', 'Blind N$_2$', 'mol kg$^{-1}$', ['lightgbm', 'spb_multi', 'unified_4996', 'unified_97862'],
         [C_LGBM, C_SPB, C_U4996, C_UNIF], ['LightGBM', 'SpbNet', 'Unif-4.9k', 'Unif-98k']),
        ('core', 'CH4_loading', 'Blind CH$_4$', 'mol kg$^{-1}$', ['lightgbm', 'spb_multi', 'phys', 'unified'],
         [C_LGBM, C_SPB, C_GEO, C_UNIF], ['LightGBM', 'SpbNet', 'Phys', 'Unified']),
        ('core', 'N2_loading', 'Blind N$_2$', 'mol kg$^{-1}$', ['lightgbm', 'spb_multi', 'phys', 'unified'],
         [C_LGBM, C_SPB, C_GEO, C_UNIF], ['LightGBM', 'SpbNet', 'Phys', 'Unified']),
    ]
    bm_mac = blind_m[(blind_m['metric'] == 'mae') & (blind_m['target'] == 'macro')]
    for ci, (ds, pan, ylbl, unit, mods, cols, xlbls) in enumerate(blind_specs):
        ax = fig.add_subplot(gs[2, ci])
        sub = blind_al[(blind_al['dataset'] == ds) & (blind_al['panel'] == pan)]
        errs, maes = [], []
        for m in mods:
            sm = sub[sub['model'] == m]
            errs.append(sm['abs_error'].values)
            rm = bm_mac[(bm_mac['dataset'] == ds) & (bm_mac['panel'] == pan) & (bm_mac['model'] == m)]
            maes.append(float(rm['value'].iloc[0]) if len(rm) else None)
        draw_spbnet_box_panel(
            ax, errs, cols, ylabel=ylbl, unit_str=unit,
            xlabels=xlbls, show_xticks=True, rng=rng, clip_pct=96.0, mae_override=maes,
        )
        if ci == 0:
            ax.text(-0.36, 1.12, 'c', transform=ax.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'Fig2_Benchmark_and_Blind.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK Fig2 (SpbNet Fig. 3 style):", out_png)


if __name__ == '__main__':
    main()
