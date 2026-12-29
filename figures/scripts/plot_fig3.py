#!/usr/bin/env python3
"""Fig. 3: Thermodynamic Physics Enforcement, Xe/Kr Mixture Validation & Three-Pillar Ablations.
1:1 visual inheritance of Base paper (SpbNet, Nat. Commun. 2026) Fig. 6 (2 mechanism curves on top +
6-panel ablation error boxplot+outlier grid on bottom), zero plain bar-chart walls.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuel_plot_utils import setup_fuel_style, save_fuel_fig, draw_spbnet_box_panel

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parents[1]

C_GREY = '#C8D1D7'
C_SPB = '#5882A6'
C_GEO = '#5E9680'
C_U4996 = '#D67E7D'
C_UNIF = '#B8525A'
C_INK = '#162830'


def main():
    font_name = setup_fuel_style()
    rng = np.random.default_rng(2026)

    core_al = pd.read_csv(ROOT / 'outputs/stage3_q3_arch/unified/core_review/aligned.csv')
    c12 = pd.read_csv(ROOT / 'outputs/stage3_q3_arch/unified/core_review/core_12.csv')
    c12_mae = c12[c12['metric'] == 'mae'].set_index('gas')
    hmof_al = pd.read_csv(ROOT / 'outputs/stage3_q3_arch/export_for_process_4b_unified/aligned.csv')
    mix_z = np.load(ROOT / 'outputs/stage3_q3_arch/affinity_checked/mix_joined.npz', allow_pickle=True)
    mix_j = json.loads((ROOT / 'outputs/stage3_q3_arch/mixture_pressure.json').read_text())

    # Match SpbNet Fig. 6 exact aspect ratio (~1.14) for <=5% AR QA pass
    fig = plt.figure(figsize=(7.6, 6.65), dpi=300)
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.90, 1.44], hspace=0.34)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.30)
    bot_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], hspace=0.64, wspace=0.38)

    # -----------------------------------------------------------------------
    # Panel a (top-left): Real Held-Out Isotherm Physics Enforcement (hMOF-7001310)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(top_gs[0, 0])
    co2 = hmof_al[hmof_al['task'].str.startswith('CO2_q_')].copy()
    co2['P'] = co2['task'].str.replace('CO2_q_', '').astype(float)
    piv_t = co2.pivot(index='sample_id', columns='P', values='truth').sort_index(axis=1)
    piv_s = co2.pivot(index='sample_id', columns='P', values='spb_multi').sort_index(axis=1)
    piv_u = co2.pivot(index='sample_id', columns='P', values='unified_97862').sort_index(axis=1)
    ps = piv_t.columns.values.astype(float)

    sid = 'hMOF-7001310'
    ax_a.axhspan(-0.1, 0.0, color='#F8ECEC', alpha=0.65, zorder=1)
    ax_a.axhline(0.0, color='#94A3B8', ls=':', lw=0.7, zorder=2)
    ax_a.plot(ps, piv_t.loc[sid].values, color='#000000', lw=1.35, marker='o', ms=4.0, label='GCMC truth', zorder=4)
    ax_a.plot(ps, piv_u.loc[sid].values, color=C_UNIF, lw=1.4, marker='D', ms=3.8, label='Unified (0% anomalies)', zorder=5)
    ax_a.plot(ps, piv_s.loc[sid].values, color=C_SPB, lw=1.3, ls='--', marker='s', ms=3.8, label='SpbNet (29% anomalies)', zorder=3)
    ax_a.annotate('Non-monotonic drop', xy=(0.5, float(piv_s.loc[sid, 0.5])), xytext=(0.45, 1.50),
                  arrowprops=dict(arrowstyle='->', color='#000000', lw=0.65), fontsize=6.2, ha='center')
    ax_a.text(0.011, 1.52, sid, fontsize=6.3, ha='left', va='top')
    ax_a.set_xscale('log')
    ax_a.set_xlim(0.008, 3.2)
    ax_a.set_ylim(-0.08, 1.66)
    ax_a.set_xlabel('CO$_2$ pressure (bar)')
    ax_a.set_ylabel('CO$_2$ uptake (mol kg$^{-1}$)')
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.grid(True, linestyle='--', linewidth=0.35, color='#CBD5E1', alpha=0.8)
    ax_a.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1',
                handlelength=1.4, borderpad=0.28)
    ax_a.text(-0.16, 1.05, 'a', transform=ax_a.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel b (top-right): Real 20/80 Xe/Kr Binary Mixture Validation
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(top_gs[0, 1])
    y_true = mix_z['y']
    y_pred = mix_z['pred']
    xe_t, xe_p = y_true[:, :3].ravel(), y_pred[:, :3].ravel()
    kr_t, kr_p = y_true[:, 3:].ravel(), y_pred[:, 3:].ravel()
    lim_max = max(float(np.nanmax(y_true)), float(np.nanmax(y_pred))) * 1.05

    ax_b.plot([0, lim_max], [0, lim_max], color='#000000', ls='--', lw=0.75, zorder=2)
    ax_b.scatter(xe_t, xe_p, s=11, color=C_UNIF, alpha=0.68, edgecolors='#000000', linewidths=0.2,
                 marker='o', label='Xe (20%)', zorder=4)
    ax_b.scatter(kr_t, kr_p, s=11, color=C_SPB, alpha=0.68, edgecolors='#000000', linewidths=0.2,
                 marker='s', label='Kr (80%)', zorder=3)
    xe_mae = float(np.nanmean(np.abs(xe_p - xe_t)))
    kr_mae = float(np.nanmean(np.abs(kr_p - kr_t)))
    ax_b.text(0.04, 0.94, f'Xe (1–10 bar): {xe_mae:.3f}', transform=ax_b.transAxes, fontsize=6.2, va='top')
    ax_b.text(0.04, 0.84, f'Kr (1–10 bar): {kr_mae:.3f}', transform=ax_b.transAxes, fontsize=6.2, va='top')
    ax_b.set_xlim(0, lim_max)
    ax_b.set_ylim(0, lim_max)
    ax_b.set_xlabel('GCMC mixture uptake (mol kg$^{-1}$)')
    ax_b.set_ylabel('Predicted uptake (mol kg$^{-1}$)')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.grid(True, linestyle='--', linewidth=0.35, color='#CBD5E1', alpha=0.8)
    ax_b.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1',
                handlelength=1.1, borderpad=0.28)
    ax_b.text(-0.16, 1.05, 'b', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel c (bottom 2x3 grid): SpbNet Fig. 6c 6-panel Ablation Box+Outlier Grid
    # -----------------------------------------------------------------------
    # Row 0 of bottom: Polar hMOF endpoints (CO2 q, CO2 Qst, N2 Qst) -> atom chemistry dominates!
    # Row 1 of bottom: Nonpolar CoREMOF endpoints (C3 S_inf, CH4 q, N2 q) -> multi-probe dominates!
    bot_specs = [
        # (row, col, gkey, ylabel, unit, df, model_cols, colors, xlabels, clip_pct)
        (0, 0, None, 'CO$_2$ uptake', 'mol kg$^{-1}$', hmof_al[hmof_al['task'].str.startswith('CO2_q_')],
         ['spb_multi', 'phys_4996', 'phys_97862', 'unified_4996', 'unified_97862'],
         [C_GREY, C_SPB, C_GEO, C_U4996, C_UNIF], ['SpbNet', 'NoChem', 'NoChem-98k', 'Unif-4.9k', 'Unif-98k'], 96.5),
        (0, 1, None, 'CO$_2$ heat', 'kJ mol$^{-1}$', hmof_al[hmof_al['task'].str.startswith('CO2_heat_')],
         ['spb_multi', 'phys_4996', 'phys_97862', 'unified_4996', 'unified_97862'],
         [C_GREY, C_SPB, C_GEO, C_U4996, C_UNIF], ['SpbNet', 'NoChem', 'NoChem-98k', 'Unif-4.9k', 'Unif-98k'], 97.5),
        (0, 2, None, 'N$_2$ heat', 'kJ mol$^{-1}$', hmof_al[hmof_al['task'].str.startswith('N2_heat_')],
         ['spb_multi', 'phys_4996', 'phys_97862', 'unified_4996', 'unified_97862'],
         [C_GREY, C_SPB, C_GEO, C_U4996, C_UNIF], ['SpbNet', 'NoChem', 'NoChem-98k', 'Unif-4.9k', 'Unif-98k'], 97.5),
        (1, 0, 'C3', 'C$_3$ $S_\\infty$', '', core_al[core_al['task'] == 'c3h6c3h8coremof'],
         ['lightgbm', 'spb_multi', 'geo', 'phys_seed1', 'unified_seed1'],
         [C_GREY, C_SPB, C_GEO, C_U4996, C_UNIF], ['LightGBM', 'SpbNet', 'NoProbe', 'Phys', 'Unified'], 97.5),
        (1, 1, 'CH4', 'CH$_4$ uptake', 'mol kg$^{-1}$', core_al[(core_al['task'] == 'ch4n2') & (core_al['target'].str.startswith('CH4'))],
         ['lightgbm', 'spb_multi', 'geo', 'phys_seed1', 'unified_seed1'],
         [C_GREY, C_SPB, C_GEO, C_U4996, C_UNIF], ['LightGBM', 'SpbNet', 'NoProbe', 'Phys', 'Unified'], 97.5),
        (1, 2, 'N2', 'N$_2$ uptake', 'mol kg$^{-1}$', core_al[(core_al['task'] == 'ch4n2') & (core_al['target'].str.startswith('N2'))],
         ['lightgbm', 'spb_multi', 'geo', 'phys_seed1', 'unified_seed1'],
         [C_GREY, C_SPB, C_GEO, C_U4996, C_UNIF], ['LightGBM', 'SpbNet', 'NoProbe', 'Phys', 'Unified'], 97.5),
    ]
    for r, c, gkey, ylbl, unit, sub, mcols, cols, xlbls, cpct in bot_specs:
        ax = fig.add_subplot(bot_gs[r, c])
        errs = [np.abs(sub[m].values - sub['truth'].values) for m in mcols]
        maes = [float(c12_mae.loc[gkey, m]) for m in mcols] if gkey is not None else None
        draw_spbnet_box_panel(
            ax, errs, cols, ylabel=ylbl, unit_str=unit,
            xlabels=xlbls, show_xticks=True, rng=rng, clip_pct=cpct, mae_override=maes,
        )
        if r == 0 and c == 0:
            ax.text(-0.28, 1.15, 'c', transform=ax.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'Fig3_Ablation_and_Physics.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK Fig3 (SpbNet Fig. 6 style):", out_png)


if __name__ == '__main__':
    main()
