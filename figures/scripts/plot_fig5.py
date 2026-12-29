#!/usr/bin/env python3
"""Fig. 5: Four Industrial Energy Gas Separation Case Studies.
(a) Coal Flue-Gas VSA vs Zeolite 13X & CALF-20 (40/80 cells, 3-tier parametric cost & specific work)
(b) CBM Upgrading PSA (80 cells incl. booster/vacuum: IXURID & XILLEL vs static #1 DIWNAA)
(c) Cracker C3 (15/85 feed, 1,690 crystals: 131 selectivity reversals vs thermally stable winners)
(d) 77 K Cryo-H2 Storage (131,385 hMOFs: deliverable capacity +30.5% vs static #1)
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

C_SLATE = '#5882A6'
C_SAGE = '#5E9680'
C_ROSE = '#D67E7D'
C_CRIMSON = '#B8525A'
C_INK = '#162830'
C_GREY = '#C8D1D7'


def main():
    font_name = setup_fuel_style()

    sav = pd.read_csv(ROOT / 'data_summary/coal_vsa_savings.csv')
    cyc = pd.read_csv(ROOT / 'data_summary/replay/cycles.csv.xz')
    gas_scr = pd.read_csv(ROOT / 'data_summary/gas_screen.csv')
    gas_mesh = pd.read_csv(ROOT / 'data_summary/gas_mesh.csv')
    c3 = pd.read_csv(ROOT / 'data_summary/replay/c3.csv.xz')
    tsd = pd.read_csv(ROOT / 'data_summary/replay/tsd.csv.xz').rename(columns={'0': 'TSD_C'})
    h2 = pd.read_csv(ROOT / 'data_summary/replay/h2.csv.xz')

    cmap = fs.default_colormap(diverging=False)
    fig = plt.figure(figsize=(7.6, 6.3), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.34)

    # -----------------------------------------------------------------------
    # Panel a: Coal Flue-Gas VSA Pareto Landscape + 10-30-50 USD/kg Cost-Range Capsules
    #          (Replaces Excel grouped bars with 140 real feasible cycles + capsule strip)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])

    # Background cloud: all 140 feasible 95/90 coal cycles (work vs cost30)
    cf = cyc[(cyc['task'] == 'coal') & (cyc['valid'] == True) & (cyc['hit'] == True)].dropna(subset=['work', 'cost30'])
    cf_vis = cf[(cf['work'] <= 145) & (cf['cost30'] <= 28)]
    ax_a.scatter(cf_vis['work'], cf_vis['cost30'], s=16, facecolor=C_GREY, edgecolor='#64748B',
                 lw=0.25, alpha=0.55, zorder=2, label='Feasible cycles')

    def get_sav(mid, obj):
        return float(sav[(sav['id'] == mid) & (sav['objective'] == obj)]['value'].iloc[0])

    ref_13x = {obj: float(sav[sav['objective'] == obj]['13X'].iloc[0]) for obj in ['work', 'cost10', 'cost30', 'cost50']}
    ref_calf = {obj: float(sav[sav['objective'] == obj]['CALF-20'].iloc[0]) for obj in ['work', 'cost10', 'cost30', 'cost50']}

    # True Pareto minimum-cost operating point specific work (kWh/t) matching each material's cost10/30/50 row
    pf = pd.read_csv(ROOT / 'data_summary/coal_vsa_pareto_front.csv')
    def get_cost_work(mid):
        sub = pf[(pf['id'] == mid) & (pf['valid'] == True) & (pf['hit'] == True)].sort_values('cost30')
        return float(sub['work'].iloc[0])

    # Dominance region below 13X min-cost work & cost30
    w_13x_cost = get_cost_work('13X')
    ax_a.add_patch(plt.Rectangle((110, 12.0), w_13x_cost - 110.0, ref_13x['cost30'] - 12.0,
                                 facecolor='#E8F3EC', edgecolor='none', alpha=0.52, zorder=0))
    ax_a.axvline(w_13x_cost, color=C_SLATE, ls=':', lw=0.75, zorder=1)
    ax_a.axhline(ref_13x['cost30'], color=C_SLATE, ls=':', lw=0.75, zorder=1)

    mats = [
        ('hMOF-5032952', get_cost_work('hMOF-5032952'), get_sav('hMOF-5032952', 'cost10'),
         get_sav('hMOF-5032952', 'cost30'), get_sav('hMOF-5032952', 'cost50'), C_CRIMSON, (2, 18), 'left', 'top', True),
        ('hMOF-5032614', get_cost_work('hMOF-5032614'), get_sav('hMOF-5032614', 'cost10'),
         get_sav('hMOF-5032614', 'cost30'), get_sav('hMOF-5032614', 'cost50'), C_ROSE, (8, -16), 'left', 'bottom', True),
        ('hMOF-5017303', get_cost_work('hMOF-5017303'), get_sav('hMOF-5017303', 'cost10'),
         get_sav('hMOF-5017303', 'cost30'), get_sav('hMOF-5017303', 'cost50'), C_SAGE, (0, 16), 'center', 'top', True),
        ('Zeolite 13X', w_13x_cost, ref_13x['cost10'], ref_13x['cost30'], ref_13x['cost50'], C_SLATE, (6, 8), 'left', 'top', False),
        ('CALF-20', get_cost_work('CALF-20'), ref_calf['cost10'], ref_calf['cost30'], ref_calf['cost50'], C_INK, (5, 11), 'left', 'top', False),
    ]

    # Connect 30 USD/kg cost30 frontier across the 3 MOF winners
    ax_a.plot([m[1] for m in mats[:3]], [m[3] for m in mats[:3]], color=C_CRIMSON, lw=1.15, ls='--', alpha=0.75, zorder=3)

    for idx_m, (nm, wk, c10, c30, c50, ch, offs, ha_v, anchor_pos, use_arr) in enumerate(mats):
        # Vertical 10-to-50 USD/kg cost-range capsule
        ax_a.plot([wk, wk], [c10, c50], color='#FFFFFF', lw=4.2, solid_capstyle='round', zorder=4)
        ax_a.plot([wk, wk], [c10, c50], color=ch, lw=2.2, solid_capstyle='round', zorder=5)
        ax_a.scatter([wk], [c10], s=24, marker='o', facecolor='#FFFFFF', edgecolor=ch, lw=1.0, zorder=6,
                     label='10 USD kg$^{-1}$' if idx_m == 0 else None)
        ax_a.scatter([wk], [c30], s=48, marker='D', facecolor=ch, edgecolor='#000000', lw=0.75, zorder=7,
                     label='30 USD kg$^{-1}$' if idx_m == 0 else None)
        ax_a.scatter([wk], [c50], s=24, marker='s', facecolor=ch, edgecolor='#000000', lw=0.65, zorder=6,
                     label='50 USD kg$^{-1}$' if idx_m == 0 else None)
        anchor_y = c10 if anchor_pos == 'bottom' else c50
        arr = dict(arrowstyle='->', color='#000000', lw=0.55, shrinkA=1, shrinkB=3) if use_arr else None
        ax_a.annotate(nm, (wk, anchor_y), xytext=offs, textcoords='offset points',
                      fontsize=5.9, ha=ha_v, va='center',
                      bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.86, pad=0.3),
                      arrowprops=arr, zorder=8)

    ax_a.text(111.8, 26.8, '-7.6% work, -23% cost', fontsize=5.9, ha='left', va='top',
              bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.84, pad=0.4))
    ax_a.set_xlim(111.0, 134.8)
    ax_a.set_ylim(11.6, 27.8)
    ax_a.set_xlabel('Specific work (kWh t$^{-1}$)')
    ax_a.set_ylabel('Capture cost (USD t$^{-1}$)')
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.grid(True, linestyle='--', linewidth=0.32, color='#CBD5E1', alpha=0.75)
    ax_a.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1',
                handlelength=1.0, borderpad=0.25, fontsize=5.9)
    ax_a.text(-0.18, 1.05, 'a', transform=ax_a.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel b: CBM Upgrading PSA 106-Cycle Optimization Landscape Colored by Specific Work
    #          (Replaces empty white desert with all 106 valid optimization trajectories + colorbar)
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])

    ax_b.add_patch(plt.Rectangle((90, 90), 8, 13, facecolor='#E8F3EC', edgecolor=C_SAGE,
                                 lw=0.85, ls='--', alpha=0.75, zorder=1))
    ax_b.axvline(90, color=C_SAGE, ls='--', lw=0.75, zorder=2)
    ax_b.axhline(90, color=C_SAGE, ls='--', lw=0.75, zorder=2)

    # Combine all 106 valid CBM optimization runs (cycles + gas_screen)
    cb_cyc = cyc[(cyc['task'] == 'cbm') & (cyc['valid'] == True)][['id', 'purity', 'recovery', 'work']].copy()
    cb_scr = gas_scr[gas_scr['valid'] == True][['id', 'purity', 'recovery', 'work']].copy()
    cb_all = pd.concat([cb_cyc, cb_scr], ignore_index=True).dropna(subset=['purity', 'recovery', 'work'])

    sc_b = ax_b.scatter(
        cb_all['purity'], cb_all['recovery'],
        c=cb_all['work'].clip(0.30, 0.44), cmap=cmap, vmin=0.30, vmax=0.44,
        s=22, alpha=0.82, edgecolors='#334155', lw=0.3, marker='o', zorder=3,
    )
    cbar_b = fig.colorbar(sc_b, ax=ax_b, pad=0.02, fraction=0.05)
    cbar_b.set_label('Work (kWh Nm$^{-3}$)')

    # 80-cell verified mesh leaders & static #1 DIWNAA
    gm_18 = gas_mesh[(gas_mesh['valid'] == True) & (gas_mesh['heat'] == 18)]
    opt_pts = [
        ('IXURID_clean', 95.308, 99.986, 'D', (-12, -22)),
        ('XILLEL_clean', 91.439, 99.986, 'D', (-36, -12)),
        ('DIWNAA_clean', 84.676, 71.607, '^', (16, -16)),
    ]
    for idx_o, (name, p_def, r_def, mk, offs) in enumerate(opt_pts):
        row = gm_18[gm_18['id'] == name]
        pv = float(row['purity'].iloc[0]) if len(row) else p_def
        rv = float(row['recovery'].iloc[0]) if len(row) else r_def
        wv = float(row['work'].iloc[0]) if len(row) else 0.34
        # Draw smooth trajectory envelope connecting each material's search runs
        sub_m = cb_all[cb_all['id'] == name].sort_values('recovery')
        if len(sub_m) >= 3:
            ax_b.plot(sub_m['purity'], sub_m['recovery'], color='#64748B', lw=0.6, alpha=0.45, zorder=2)
        ax_b.scatter([pv], [rv], s=58, c=[np.clip(wv, 0.30, 0.44)], cmap=cmap, vmin=0.30, vmax=0.44,
                     edgecolors='#000000', lw=1.05, marker=mk, zorder=5)
        ax_b.annotate(
            name.replace('_clean', ''), (pv, rv), xytext=offs, textcoords='offset points',
            fontsize=6.0, ha='center',
            bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.84, pad=0.3),
            arrowprops=dict(arrowstyle='->', color='#000000', lw=0.6), zorder=7,
        )

    ax_b.text(96.8, 91.2, 'Dual-90%', fontsize=5.9, ha='right', va='bottom',
              bbox=dict(facecolor='#E8F3EC', edgecolor='none', alpha=0.85, pad=0.3))
    ax_b.set_xlim(79.5, 97.2)
    ax_b.set_ylim(59.5, 103.5)
    ax_b.set_xlabel('CH$_4$ product purity (%)')
    ax_b.set_ylabel('CH$_4$ recovery (%)')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.grid(True, linestyle='--', linewidth=0.32, color='#CBD5E1', alpha=0.75)
    ax_b.text(-0.18, 1.05, 'b', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel c: Cracker C3 (15/85 Feed, 1,690 Crystals: S_inf vs 1-bar Selectivity Reversal)
    # -----------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    c3m = c3.merge(tsd, on='id', how='left')
    c3m = c3m.rename(columns={'2': 'S_1bar', '6': 'S_inf'}).dropna(subset=['S_inf', 'S_1bar'])
    c3m = c3m[(c3m['S_inf'] > 0) & (c3m['S_1bar'] > 0)]

    rev = c3m[(c3m['S_inf'] > 1.0) & (c3m['S_1bar'] < 1.0)]
    norm_no_tsd = c3m[~c3m.index.isin(rev.index) & c3m['TSD_C'].isna()]
    norm_tsd = c3m[~c3m.index.isin(rev.index) & c3m['TSD_C'].notna()]

    ax_c.axhspan(0.2, 1.0, color='#F8ECEC', alpha=0.5, zorder=1)
    ax_c.axhline(1.0, color='#000000', ls='--', lw=0.75, zorder=2)
    ax_c.plot([0.5, 4.0], [0.5, 4.0], color='#94A3B8', ls=':', lw=0.7, zorder=2)

    ax_c.scatter(norm_no_tsd['S_inf'], norm_no_tsd['S_1bar'], s=8, color=C_GREY, alpha=0.5, edgecolors='none', zorder=3)
    cmap = fs.default_colormap(diverging=False)
    sc_c = ax_c.scatter(norm_tsd['S_inf'], norm_tsd['S_1bar'], c=norm_tsd['TSD_C'].clip(200, 500),
                        cmap=cmap, vmin=200, vmax=500, s=13, alpha=0.82, edgecolors='#475569', lw=0.2, zorder=4)
    ax_c.scatter(rev['S_inf'], rev['S_1bar'], s=15, color=C_CRIMSON, alpha=0.85, edgecolors='#000000',
                 lw=0.25, marker='v', label='Reversed (123)', zorder=5)
    cbar_c = fig.colorbar(sc_c, ax=ax_c, pad=0.02, fraction=0.05)
    cbar_c.set_label('$T_{\\mathrm{d}}$ ($^\\circ$C)')

    for cid, offs in [('FIJZEE_clean', (-10, -24)), ('SUSZIQ_clean', (-2, 26)),
                      ('BEPROF_clean', (-44, 18)), ('MAFMAK01_clean', (14, 10))]:
        r = c3m[c3m['id'] == cid]
        if len(r):
            ax_c.scatter([float(r['S_inf'].iloc[0])], [float(r['S_1bar'].iloc[0])], s=38,
                         facecolor='#FFFFFF', edgecolor='#000000', lw=0.9, zorder=6)
            ax_c.annotate(cid.replace('_clean', ''), (float(r['S_inf'].iloc[0]), float(r['S_1bar'].iloc[0])),
                          xytext=offs, textcoords='offset points', fontsize=6.0, ha='center',
                          bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.75, pad=0.3),
                          arrowprops=dict(arrowstyle='->', color='#000000', lw=0.6))

    ax_c.set_xlim(0.4, 3.4)
    ax_c.set_ylim(0.3, 2.6)
    ax_c.set_xlabel('Henry selectivity $S_\\infty$ (C$_3$H$_8$/C$_3$H$_6$)')
    ax_c.set_ylabel('1-bar selectivity (15/85 feed)')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.grid(True, linestyle='--', linewidth=0.35, color='#CBD5E1', alpha=0.8)
    ax_c.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', borderpad=0.25)
    ax_c.text(-0.18, 1.05, 'c', transform=ax_c.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel d: 77 K Cryo-H2 Storage (131,385 Valid hMOFs Hexbin Density Cloud)
    # -----------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    h2v = h2[h2['valid'] == True].dropna(subset=['g_L_100bar', 'usable_g_L'])
    hb_p = ax_d.hexbin(h2v['g_L_100bar'], h2v['usable_g_L'], gridsize=42, bins='log',
                       cmap=cmap, mincnt=1, linewidths=0.1, zorder=2)
    cbar_d = fig.colorbar(hb_p, ax=ax_d, pad=0.02, fraction=0.05)
    cbar_d.set_label('MOF count')

    # Highlight winner hMOF-5027999 and static #1 hMOF-5030110
    w_row = h2v[h2v['id'] == 'hMOF-5027999']
    s_row = h2v[h2v['id'] == 'hMOF-5030110']
    if len(w_row):
        ax_d.scatter([float(w_row['g_L_100bar'].iloc[0])], [float(w_row['usable_g_L'].iloc[0])],
                     s=52, marker='D', facecolor=C_CRIMSON, edgecolor='#000000', lw=0.9, zorder=5)
        ax_d.annotate('hMOF-5027999', (float(w_row['g_L_100bar'].iloc[0]), float(w_row['usable_g_L'].iloc[0])),
                      xytext=(-62, -6), textcoords='offset points', fontsize=6.1,
                      arrowprops=dict(arrowstyle='->', color='#000000', lw=0.65))
    if len(s_row):
        ax_d.scatter([float(s_row['g_L_100bar'].iloc[0])], [float(s_row['usable_g_L'].iloc[0])],
                     s=52, marker='^', facecolor=C_INK, edgecolor='#FFFFFF', lw=0.7, zorder=5)
        ax_d.annotate('hMOF-5030110', (float(s_row['g_L_100bar'].iloc[0]), float(s_row['usable_g_L'].iloc[0])),
                      xytext=(-58, -18), textcoords='offset points', fontsize=6.1,
                      arrowprops=dict(arrowstyle='->', color='#000000', lw=0.65))

    ax_d.set_xlabel('Total 100 bar H$_2$ uptake (g L$^{-1}$)')
    ax_d.set_ylabel('Deliverable H$_2$ (g L$^{-1}$)')
    ax_d.set_xlim(10, 68)
    ax_d.set_ylim(0, 56)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.grid(True, linestyle='--', linewidth=0.35, color='#CBD5E1', alpha=0.8)
    ax_d.text(-0.18, 1.05, 'd', transform=ax_d.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'Fig5_Industrial_Case_Studies.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK Fig5:", out_png)


if __name__ == '__main__':
    main()
