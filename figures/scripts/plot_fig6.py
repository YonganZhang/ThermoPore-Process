#!/usr/bin/env python3
"""Fig. 6: End-to-End Surrogate-to-Fixed-Bed PDE Replays (1,200 Dev Solves) & Blind Process Verification (131 Solves).
Upgraded from plain bar charts to per-crystal PDE residual box+outlier distributions (SpbNet Fig. 3/6 visual grammar)
plus crystal-by-crystal blind slope-drop verification.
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

C_LGBM = '#C8D1D7'
C_SPB = '#5882A6'
C_GEO = '#5E9680'
C_U4996 = '#D67E7D'
C_UNIF = '#B8525A'
C_INK = '#162830'


def main():
    font_name = setup_fuel_style()
    rng = np.random.default_rng(2026)

    cbm_res = pd.read_csv(ROOT / 'data_summary/downstream_cbm_unified/residuals.csv')
    coal_97 = pd.read_csv(ROOT / 'data_summary/replay/unified_97862_process.csv.xz')
    coal_49 = pd.read_csv(ROOT / 'data_summary/replay/unified_4996_process.csv.xz')
    coal_97_m = pd.read_csv(ROOT / 'data_summary/downstream_coal_metrics.csv')
    coal_49_m = pd.read_csv(ROOT / 'data_summary/replay/unified_4996_metrics.csv.xz')
    blind_p = pd.read_csv(ROOT / 'data_summary/replay/scored_process.csv.xz')
    blind_m = pd.read_csv(ROOT / 'data_summary/blind_process_metrics.csv')

    fig = plt.figure(figsize=(7.2, 7.1), dpi=300)
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.05, 1.05], hspace=0.54)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.38)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.42)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.34)

    # -----------------------------------------------------------------------
    # Row 0 (a): 4A CBM Same-Downstream PDE Replay (n=40, 240 solves incl. Unified) - box+outlier
    # -----------------------------------------------------------------------
    cbm_mods = ['lightgbm', 'spb_multi', 'pore', 'phys', 'unified']
    cbm_cols = [C_LGBM, C_SPB, C_GEO, C_U4996, C_UNIF]
    cbm_lbls = ['LightGBM', 'SpbNet', 'Geo', 'Phys', 'Unified']
    cbm_kpis = [
        ('CBM purity error', 'pp', 'purity_error'),
        ('CBM recovery error', 'pp', 'recovery_error'),
        ('CBM work error', 'kWh Nm$^{-3}$', 'work_error'),
    ]
    for ci, (ylbl, unit, col_k) in enumerate(cbm_kpis):
        ax = fig.add_subplot(gs_a[0, ci])
        errs = [np.abs(cbm_res[cbm_res['model'] == m][col_k].values) for m in cbm_mods]
        draw_spbnet_box_panel(
            ax, errs, cbm_cols, ylabel=ylbl, unit_str=unit,
            xlabels=cbm_lbls, show_xticks=True, rng=rng, clip_pct=96.5,
        )
        if ci == 0:
            ax.text(-0.26, 1.12, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Row 1 (b): 4B Coal End-to-End PDE Replay (n=198 full, predicted uptake + predicted Qst)
    # -----------------------------------------------------------------------
    # Build paired per-crystal absolute errors against oracle on the locked n=198 common panel
    mem97 = pd.read_csv(ROOT / 'data_summary/replay/unified_97862_membership.csv.xz')
    mem49 = pd.read_csv(ROOT / 'data_summary/replay/unified_4996_membership.csv.xz')
    locked_common = set(mem97[mem97['common'] == True]['id']) & set(mem49[mem49['common'] == True]['id'])
    or97 = coal_97[(coal_97['model'] == 'oracle') & (coal_97['valid'] == True)].set_index('id')
    spb_p = coal_97[(coal_97['model'] == 'spb_multi') & (coal_97['valid'] == True)].set_index('id')
    u97_p = coal_97[(coal_97['model'] == 'unified_97862') & (coal_97['valid'] == True)].set_index('id')
    u49_p = coal_49[(coal_49['model'] == 'unified_4996') & (coal_49['valid'] == True)].set_index('id')
    common_ids = sorted(set(or97.index) & set(spb_p.index) & set(u97_p.index) & set(u49_p.index) & locked_common)
    assert len(common_ids) == 198, f'Expected 198 locked common IDs, got {len(common_ids)}'

    coal_kpis = [
        ('Coal purity error', 'pp', 'purity', 94.0),
        ('Coal recovery error', 'pp', 'recovery', 94.0),
        ('Coal work error', 'kWh t$^{-1}$', 'work', 92.0),
        ('Coal cost error', 'USD t$^{-1}$', 'usd_t_30', 92.0),
    ]
    for ci, (ylbl, unit, col_k, cpct) in enumerate(coal_kpis):
        ax = fig.add_subplot(gs_b[0, ci])
        e_spb = np.abs(spb_p.loc[common_ids, col_k].values - or97.loc[common_ids, col_k].values)
        e_u49 = np.abs(u49_p.loc[common_ids, col_k].values - or97.loc[common_ids, col_k].values)
        e_u97 = np.abs(u97_p.loc[common_ids, col_k].values - or97.loc[common_ids, col_k].values)
        # Official verified full-panel MAEs for top annotation
        m_spb = float(coal_97_m[(coal_97_m['sample'] == 'common') & (coal_97_m['model'] == 'spb_multi') & (coal_97_m['metric'] == col_k)]['mae'].iloc[0])
        m_u49 = float(coal_49_m[(coal_49_m['sample'] == 'common') & (coal_49_m['model'] == 'unified_4996') & (coal_49_m['metric'] == col_k)]['mae'].iloc[0])
        m_u97 = float(coal_97_m[(coal_97_m['sample'] == 'common') & (coal_97_m['model'] == 'unified_97862') & (coal_97_m['metric'] == col_k)]['mae'].iloc[0])
        draw_spbnet_box_panel(
            ax, [e_spb, e_u49, e_u97], [C_SPB, C_U4996, C_UNIF],
            ylabel=ylbl, unit_str=unit, xlabels=['SpbNet', 'Unif-4.9k', 'Unif-98k'],
            show_xticks=True, rng=rng, clip_pct=cpct, mae_override=[m_spb, m_u49, m_u97],
        )
        if ci == 0:
            ax.text(-0.36, 1.12, 'b', transform=ax.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Row 2 (c & d): Q3.3 One-Shot Blind Fixed-Bed Verification (Paired Crystal-by-Crystal Drop)
    # -----------------------------------------------------------------------
    # Panel c: Blind Coal (n=8, end-to-end predicted_heat vs uptake oracle)
    ax_c = fig.add_subplot(gs_c[0, 0])
    bo = blind_p[(blind_p['phase'] == 'uptake') & (blind_p['model'] == 'oracle') & (blind_p['valid'] == True)].set_index('id')
    bc = blind_p[(blind_p['phase'] == 'predicted_heat') & (blind_p['valid'] == True)]
    bs = bc[bc['model'] == 'spb_multi'].set_index('id')
    bu4 = bc[bc['model'] == 'unified_4996'].set_index('id')
    bu9 = bc[bc['model'] == 'unified_97862'].set_index('id')
    bids = sorted(set(bo.index) & set(bs.index) & set(bu4.index) & set(bu9.index))

    es_w = np.abs(bs.loc[bids, 'work'].values - bo.loc[bids, 'work'].values)
    eu4_w = np.abs(bu4.loc[bids, 'work'].values - bo.loc[bids, 'work'].values)
    eu9_w = np.abs(bu9.loc[bids, 'work'].values - bo.loc[bids, 'work'].values)

    xs = [0, 1, 2]
    for i in range(len(bids)):
        ax_c.plot(xs, [es_w[i], eu4_w[i], eu9_w[i]], color='#94A3B8', lw=0.75, alpha=0.7, zorder=2)
    ax_c.scatter(np.zeros(len(bids)), es_w, s=28, facecolor=C_SPB, edgecolor='#000000', lw=0.5, zorder=4)
    ax_c.scatter(np.ones(len(bids)), eu4_w, s=28, facecolor=C_U4996, edgecolor='#000000', lw=0.5, zorder=4)
    ax_c.scatter(np.full(len(bids), 2.0), eu9_w, s=32, facecolor=C_UNIF, edgecolor='#000000', lw=0.6, marker='D', zorder=5)
    # Overlay mean MAE trend + clean top MAE row (zero collision with scatter points)
    means_c = [float(np.mean(es_w)), float(np.mean(eu4_w)), float(np.mean(eu9_w))]
    ax_c.plot(xs, means_c, color='#000000', lw=1.5, ls='--', marker='s', ms=4.5,
              markerfacecolor='#FFFFFF', markeredgecolor='#000000', zorder=6, label='Mean')
    ymax_c = max(float(es_w.max()), 35.0) * 1.18
    for xi, mv in zip(xs, means_c):
        ax_c.text(xi, ymax_c * 0.97, f'{mv:.1f}', ha='center', va='top', fontsize=6.2,
                  bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.85, pad=0.5))

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(['SpbNet (4.9k)', 'Unified (4.9k)', 'Unified (98k)'])
    ax_c.set_xlim(-0.38, 2.38)
    ax_c.set_ylim(-2.0, ymax_c * 1.05)
    ax_c.set_ylabel('Blind coal work error (kWh t$^{-1}$)')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.yaxis.grid(True, linestyle='--', linewidth=0.35, color='#CBD5E1', alpha=0.8)
    ax_c.legend(loc='upper right', bbox_to_anchor=(1.0, 0.86), frameon=True,
                facecolor='#FFFFFF', edgecolor='#CBD5E1', borderpad=0.25)
    ax_c.text(-0.18, 1.08, 'c', transform=ax_c.transAxes, fontsize=10, fontweight='bold')

    # Panel d: Blind CBM (n=15) crystal-by-crystal work error drop
    ax_d = fig.add_subplot(gs_c[0, 1])
    bm_c = blind_p[(blind_p['phase'] == 'cbm') & (blind_p['valid'] == True)]
    c_or = bm_c[bm_c['model'] == 'oracle'].set_index('id')
    c_lg = bm_c[bm_c['model'] == 'lightgbm'].set_index('id')
    c_sp = bm_c[bm_c['model'] == 'spb_multi'].set_index('id')
    c_ph = bm_c[bm_c['model'] == 'phys'].set_index('id')
    c_un = bm_c[bm_c['model'] == 'unified'].set_index('id')
    cids = sorted(set(c_or.index) & set(c_lg.index) & set(c_sp.index) & set(c_ph.index) & set(c_un.index))

    e_lg = np.abs(c_lg.loc[cids, 'work'].values - c_or.loc[cids, 'work'].values)
    e_sp = np.abs(c_sp.loc[cids, 'work'].values - c_or.loc[cids, 'work'].values)
    e_ph = np.abs(c_ph.loc[cids, 'work'].values - c_or.loc[cids, 'work'].values)
    e_un = np.abs(c_un.loc[cids, 'work'].values - c_or.loc[cids, 'work'].values)

    xd = [0, 1, 2, 3]
    for i in range(len(cids)):
        ax_d.plot(xd, [e_lg[i], e_sp[i], e_ph[i], e_un[i]], color='#94A3B8', lw=0.65, alpha=0.6, zorder=2)
    for xi, arr, col_hex, mk in [(0, e_lg, C_LGBM, 'o'), (1, e_sp, C_SPB, 'o'),
                                 (2, e_ph, C_U4996, 's'), (3, e_un, C_UNIF, 'D')]:
        ax_d.scatter(np.full(len(cids), xi), arr, s=24, facecolor=col_hex, edgecolor='#000000', lw=0.45, marker=mk, zorder=4)
    means_d = [float(np.mean(e_lg)), float(np.mean(e_sp)), float(np.mean(e_ph)), float(np.mean(e_un))]
    ax_d.plot(xd, means_d, color='#000000', lw=1.5, ls='--', marker='s', ms=4.5,
              markerfacecolor='#FFFFFF', markeredgecolor='#000000', zorder=6, label='Mean')
    ymax_d = 0.58
    for xi, mv in zip(xd, means_d):
        ax_d.text(xi, ymax_d * 0.97, f'{mv:.3f}', ha='center', va='top', fontsize=6.1,
                  bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.85, pad=0.5))

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(['LightGBM', 'SpbNet', 'Phys', 'Unified'])
    ax_d.set_xlim(-0.38, 3.38)
    ax_d.set_ylim(-0.02, ymax_d * 1.04)
    ax_d.set_ylabel('Blind CBM work error (kWh Nm$^{-3}$)')
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.yaxis.grid(True, linestyle='--', linewidth=0.35, color='#CBD5E1', alpha=0.8)
    ax_d.legend(loc='upper right', bbox_to_anchor=(1.0, 0.86), frameon=True,
                facecolor='#FFFFFF', edgecolor='#CBD5E1', borderpad=0.25)
    ax_d.text(-0.18, 1.08, 'd', transform=ax_d.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'Fig6_Downstream_Replay_and_Blind.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK Fig6 (SpbNet residual box + blind crystal drop):", out_png)


if __name__ == '__main__':
    main()
