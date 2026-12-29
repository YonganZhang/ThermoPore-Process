#!/usr/bin/env python3
"""Fig. 4 (Final De-Cluttered & Left-Aligned Edition):
Material-Process Disconnect Across Equilibrium & Non-Isothermal Fixed-Bed PDEs
and Structure-Dependent Qst Thermal-Swing Failure Cliffs.
- Independent top/bottom left margins so Panel c uses full horizontal width without left whitespace gap.
- Clean, uncluttered Panels c & d (removed dense inline numeric annotations and y=90 dashed line per user review).
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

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

    eq_disc = json.loads((ROOT / 'data_summary/equilibrium_disconnect.json').read_text())
    pde_disc = json.loads((ROOT / 'data_summary/fixed_bed_disconnect.json').read_text())
    rank_c = pd.read_csv(ROOT / 'data_summary/replay/rank_coal_15_4600_2400.csv.xz')
    panel = pd.read_csv(ROOT / 'data_summary/replay/panel.csv.xz')
    hc = pd.read_csv(ROOT / 'data_summary/replay/heat_coal_15_4600_2400.csv.xz')
    hs = pd.read_csv(ROOT / 'data_summary/heat_sensitivity.csv')
    hb = pd.read_csv(ROOT / 'data_summary/heat_boundary.csv')

    coal_pan = panel[panel['task'] == 'coal'][['id', 'used_heat1']].copy()
    m_df = rank_c.merge(coal_pan, on='id', how='inner').dropna(
        subset=['rank_static_point', 'rank_compliance', 'work', 'recovery_pct', 'used_heat1']
    )

    cmap = fs.default_colormap(diverging=False)
    norm_q = Normalize(vmin=15.0, vmax=50.0)

    fig = plt.figure(figsize=(7.8, 6.45), dpi=300)

    # Independent top and bottom grids so Panel a's long y-labels never create empty space left of Panel c!
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.155, right=0.94, top=0.955, bottom=0.565,
                               width_ratios=[0.94, 1.16], wspace=0.39)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.085, right=0.94, top=0.455, bottom=0.075,
                               width_ratios=[1.08, 1.06], wspace=0.25)

    # -----------------------------------------------------------------------
    # Panel a: 8 x 3 Full-Bordered Multi-Metric Disconnect Severity Heatmap
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0, 0])
    eq_rows = []
    for r in eq_disc['rows']:
        g = r.get('gas', '')
        sc = r.get('score', '')
        hi = str(r.get('high_bar', ''))
        lo = str(r.get('low_bar', ''))
        rho = float(r['spearman'])
        flip_pct = 50.0 * (1.0 - float(r['kendall']))
        hit_pct = 100.0 * float(r['overlap50']) / 50.0
        if g == 'CO2' and hi == '2.5' and lo == '0.1' and sc == 'working_capacity':
            eq_rows.append(('High-P CO$_2$ (eq.)', rho, flip_pct, hit_pct))
        elif g == 'CH4' and hi == '4.5' and lo == '0.5':
            eq_rows.append(('High-P CH$_4$ (eq.)', rho, flip_pct, hit_pct))
        elif g == 'H2' and hi == '100':
            eq_rows.append(('Cryo H$_2$ (eq.)', rho, flip_pct, hit_pct))
        elif g == 'CO2' and hi == '0.1' and lo == '0.01' and sc == 'working_capacity' and rho < 0.8:
            eq_rows.append(('Flue CO$_2$ (eq.)', rho, flip_pct, hit_pct))
    eq_rows.sort(key=lambda t: -t[1])

    coal_sd = {x['score']: x for x in pde_disc['coal_15_4600_2400']['static_disconnect']}
    cbm_sd = {x['score']: x for x in pde_disc['cbm']['static_disconnect']}

    def pde_tuple(lbl, d):
        rho = float(d['spearman'])
        flip_pct = 100.0 * float(d['discordant']) / float(d['comparable'])
        hit_pct = 100.0 * float(d['top10_overlap']) / 10.0
        return (lbl, rho, flip_pct, hit_pct)

    all_rows = eq_rows + [
        pde_tuple('Coal VSA (0.1 bar)', coal_sd['static_point']),
        pde_tuple('Coal VSA (WC)', coal_sd['working']),
        pde_tuple('CBM PSA (10 bar)', cbm_sd['static_high']),
        pde_tuple('CBM PSA (WC)', cbm_sd['working']),
    ]

    sev = np.zeros((len(all_rows), 3))
    txt_mat = []
    for ri, (lbl, rho, flip_p, hit_p) in enumerate(all_rows):
        sev[ri, 0] = np.clip((1.0 - rho) / 2.0, 0.0, 1.0)
        sev[ri, 1] = np.clip(flip_p / 100.0, 0.0, 1.0)
        sev[ri, 2] = np.clip(1.0 - hit_p / 100.0, 0.0, 1.0)
        txt_mat.append([f'{rho:+.2f}', f'{flip_p:.1f}%', f'{hit_p:.0f}%'])

    im_a = ax_a.imshow(sev, cmap=cmap, vmin=0.0, vmax=1.0, aspect='auto', interpolation='nearest')
    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels(['Spearman $\\rho$', 'Rank flip', 'Top-$k$ hit'], fontsize=6.2)
    ax_a.set_yticks(np.arange(len(all_rows)))
    ax_a.set_yticklabels([r[0] for r in all_rows], fontsize=6.2)
    ax_a.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(all_rows), 1), minor=True)
    ax_a.grid(which='minor', color='#000000', linestyle='-', linewidth=0.55)
    ax_a.tick_params(which='minor', bottom=False, left=False)
    for sp in ax_a.spines.values():
        sp.set_visible(True)
        sp.set_color('#000000')
        sp.set_linewidth(0.8)
    ax_a.axhline(3.5, color='#000000', lw=1.6, zorder=5)

    for ri in range(len(all_rows)):
        for ci in range(3):
            v = sev[ri, ci]
            tcol = '#FFFFFF' if v >= 0.72 else '#000000'
            ax_a.text(ci, ri, txt_mat[ri][ci], ha='center', va='center', fontsize=6.1, color=tcol)

    cbar_a = fig.colorbar(im_a, ax=ax_a, pad=0.025, fraction=0.055)
    cbar_a.set_label('Disconnect index', fontsize=6.3)
    cbar_a.set_ticks([0.0, 0.5, 1.0])
    cbar_a.set_ticklabels(['0.0', '0.5', '1.0'])
    cbar_a.ax.tick_params(labelsize=5.9)
    fig.text(0.015, 0.965, 'a', fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel b: Static Rank vs PDE Compliance Rank Quadrant Reversal Map + 2D KDE Contours
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[0, 1])

    ax_b.add_patch(plt.Rectangle((0, 48), 26, 48, facecolor='#F9E6E8', edgecolor='none', alpha=0.65, zorder=0))
    ax_b.add_patch(plt.Rectangle((35, 0), 61, 16, facecolor='#E8F3EC', edgecolor='none', alpha=0.72, zorder=0))

    xs_r = m_df['rank_static_point'].values.astype(float)
    ys_r = m_df['rank_compliance'].values.astype(float)
    try:
        kde = gaussian_kde(np.vstack([xs_r, ys_r]), bw_method=0.45)
        gx, gy = np.mgrid[1:95:60j, 1:95:60j]
        gz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        lvls = np.linspace(gz.max() * 0.25, gz.max() * 0.92, 5)
        ax_b.contour(gx, gy, gz, levels=lvls, colors='#7B9AB6', linewidths=0.55, alpha=0.65, zorder=1)
    except Exception:
        pass

    ax_b.plot([1, 95], [1, 95], color='#64748B', ls='--', lw=0.75, zorder=2)

    fail = m_df[~m_df['meets_target']]
    ok = m_df[m_df['meets_target']]

    sc_b = ax_b.scatter(
        fail['rank_static_point'], fail['rank_compliance'],
        c=fail['used_heat1'].clip(15, 50), cmap=cmap, norm=norm_q,
        s=24, alpha=0.78, edgecolors='#334155', linewidths=0.35, marker='o', zorder=3, label='Fail 95/90',
    )
    ax_b.scatter(
        ok['rank_static_point'], ok['rank_compliance'],
        c=ok['used_heat1'].clip(15, 50), cmap=cmap, norm=norm_q,
        s=52, alpha=0.98, edgecolors='#000000', linewidths=0.95, marker='D', zorder=5, label='Pass 95/90',
    )

    cbar_b = fig.colorbar(sc_b, ax=ax_b, pad=0.02, fraction=0.048)
    cbar_b.set_label('$Q_{\\mathrm{st}}$ (kJ mol$^{-1}$)')

    callouts = [
        ('hMOF-1003126', (16, 14), 'left'),
        ('hMOF-5032952', (8, 28), 'left'),
        ('hMOF-5017303', (-24, 34), 'right'),
    ]
    for cid, offs, ha_v in callouts:
        row = m_df[m_df['id'] == cid]
        if len(row):
            rx, ry = float(row['rank_static_point'].iloc[0]), float(row['rank_compliance'].iloc[0])
            ax_b.annotate(
                cid, (rx, ry), xytext=offs, textcoords='offset points',
                fontsize=6.0, ha=ha_v,
                bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.84, pad=0.4),
                arrowprops=dict(arrowstyle='->', color='#000000', lw=0.65), zorder=7,
            )

    ax_b.text(3.0, 91.5, 'False-positive trap', fontsize=6.0, ha='left', va='top')
    ax_b.text(93.5, 14.8, 'Hidden winners', fontsize=6.0, ha='right', va='top')

    ax_b.set_xlim(0, 96)
    ax_b.set_ylim(0, 96)
    ax_b.set_xticks([1, 25, 50, 75, 93])
    ax_b.set_yticks([1, 25, 50, 75, 93])
    ax_b.set_xlabel('Static 0.1 bar uptake rank')
    ax_b.set_ylabel('Fixed-bed process rank')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.grid(True, linestyle='--', linewidth=0.32, color='#CBD5E1', alpha=0.75)
    ax_b.legend(loc='upper right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', borderpad=0.25, fontsize=6.1)
    ax_b.text(-0.18, 1.05, 'b', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel c: Full-Width Clean Composite — Top 1x8 Qst-Bin Pass Strip +
    #          Bottom 93-MOF Cohort Cloud & Causal Thermal-Swing Cliff Curves (zero text clutter)
    # -----------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 0], height_ratios=[0.20, 1.0], hspace=0.06)
    ax_ct = fig.add_subplot(gs_c[0, 0])
    ax_c = fig.add_subplot(gs_c[1, 0])

    hc_sel = hc[hc['scope'] == 'selected_panel'].sort_values('low')
    rates = hc_sel['pass_fraction'].values.reshape(1, -1) * 100.0
    ax_ct.imshow(rates, cmap=cmap, vmin=0.0, vmax=50.0, aspect='auto',
                 extent=[15.0, 55.0, 0.0, 1.0], interpolation='nearest')
    for edge in range(15, 56, 5):
        ax_ct.axvline(edge, color='#000000', lw=0.55)
    for sp in ax_ct.spines.values():
        sp.set_visible(True)
        sp.set_color('#000000')
        sp.set_linewidth(0.75)
    for _, row in hc_sel.iterrows():
        cx = 0.5 * (float(row['low']) + float(row['high_exclusive']))
        nm, nt = int(row['n_meeting']), int(row['n'])
        tcol = '#FFFFFF' if float(row['pass_fraction']) >= 0.36 else '#000000'
        ax_ct.text(cx, 0.5, f'{nm}/{nt}', ha='center', va='center', fontsize=5.8, color=tcol)
    ax_ct.set_xlim(15.0, 55.0)
    ax_ct.set_xticks([])
    ax_ct.set_yticks([0.5])
    ax_ct.set_yticklabels(['Pass'], fontsize=6.0)
    ax_ct.tick_params(axis='y', length=0)
    fig.text(0.015, 0.470, 'c', fontsize=10, fontweight='bold')

    coal_hs = hs[hs['task'] == 'coal'][['id', 'heat', 'purity', 'recovery', 'work', 'hit']].copy()
    coal_hb = hb[['id', 'heat', 'purity', 'recovery', 'work', 'hit']].copy()
    sweep = pd.concat([coal_hs, coal_hb], ignore_index=True).drop_duplicates(subset=['id', 'heat']).sort_values(['id', 'heat'])

    # Subtle feasible/infeasible regime backdrop (no dashed y=90 line, no busy numeric annotations)
    ax_c.axhspan(90.0, 97.5, facecolor='#E8F3EC', alpha=0.50, zorder=0)
    ax_c.axhspan(52.0, 90.0, facecolor='#FBECEF', alpha=0.28, zorder=0)
    ax_c.axvspan(27.0, 27.5, facecolor=C_CRIMSON, alpha=0.22, zorder=1)
    ax_c.axvspan(38.0, 38.5, facecolor=C_SLATE, alpha=0.22, zorder=1)

    f_vis = fail[fail['recovery_pct'] >= 52.0]
    ax_c.scatter(f_vis['used_heat1'], f_vis['recovery_pct'], s=16, facecolor=C_GREY,
                 edgecolor='#64748B', lw=0.28, alpha=0.60, zorder=2, label='Fail 95/90')
    ax_c.scatter(ok['used_heat1'], ok['recovery_pct'], s=36, facecolor=C_SAGE,
                 edgecolor='#000000', lw=0.65, marker='D', alpha=0.92, zorder=4, label='Pass 95/90')

    specs = [
        ('hMOF-5032952', C_CRIMSON, 'o', 27.25),
        ('hMOF-5032614', C_SLATE, 's', 38.25),
    ]
    for mid, col_hex, mk, cliff in specs:
        d = sweep[sweep['id'] == mid].sort_values('heat')
        xv, yv = d['heat'].values, d['recovery'].values
        ax_c.plot(xv, yv, color='#FFFFFF', lw=3.0, zorder=4)
        ax_c.plot(xv, yv, color=col_hex, lw=1.7, marker=mk, ms=4.0,
                  markeredgecolor='#000000', markeredgewidth=0.45, label=mid, zorder=5)
        ax_c.scatter([cliff], [90.0], s=48, marker='D', facecolor='#FFFFFF',
                     edgecolor=col_hex, lw=1.35, zorder=6)

    ax_c.set_xlim(15.0, 55.0)
    ax_c.set_ylim(53.0, 97.0)
    ax_c.set_xlabel('CO$_2$ isosteric heat $Q_{\\mathrm{st}}$ (kJ mol$^{-1}$)')
    ax_c.set_ylabel('CO$_2$ recovery (%)')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.grid(True, linestyle='--', linewidth=0.32, color='#CBD5E1', alpha=0.72)
    ax_c.legend(loc='lower left', ncol=2, frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1',
                columnspacing=0.7, handlelength=1.2, borderpad=0.28, fontsize=5.8)

    # -----------------------------------------------------------------------
    # Panel d: Clean Coupled (Specific Work, CO2 Recovery) Trajectory Colored by Qst
    #          over the 93-MOF Global Cloud (zero extra text clutter or y=90 dashed line)
    # -----------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[0, 1])

    ax_d.axhspan(90.0, 102.0, facecolor='#E8F3EC', alpha=0.50, zorder=0)
    ax_d.axhspan(58.0, 90.0, facecolor='#FBECEF', alpha=0.28, zorder=0)

    bg = m_df[(m_df['work'] <= 245) & (m_df['recovery_pct'] >= 58)]
    ax_d.scatter(bg['work'], bg['recovery_pct'], s=18, facecolor=C_GREY, edgecolor='#64748B',
                 lw=0.3, alpha=0.58, zorder=2, label='93-MOF panel')

    traj_styles = [('hMOF-5032952', 'o'), ('hMOF-5032614', 's')]
    last_lc = None
    for mid, mk in traj_styles:
        d = sweep[sweep['id'] == mid].sort_values('heat')
        xv, yv, qv = d['work'].values, d['recovery'].values, d['heat'].values
        ax_d.plot(xv, yv, color='#FFFFFF', lw=3.2, zorder=3)
        pts = np.array([xv, yv]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=norm_q, linewidths=2.1, zorder=4)
        lc.set_array(0.5 * (qv[:-1] + qv[1:]))
        ax_d.add_collection(lc)
        last_lc = lc
        ax_d.scatter(xv, yv, c=qv.clip(15, 50), cmap=cmap, norm=norm_q,
                     s=27, marker=mk, edgecolors='#000000', lw=0.5, zorder=5)
        mi = len(xv) // 2
        if mi + 1 < len(xv):
            ax_d.annotate('', xy=(xv[mi + 1], yv[mi + 1]), xytext=(xv[mi], yv[mi]),
                          arrowprops=dict(arrowstyle='->', color='#000000', lw=0.9), zorder=6)

    d1 = sweep[sweep['id'] == 'hMOF-5032952'].sort_values('heat')
    d2 = sweep[sweep['id'] == 'hMOF-5032614'].sort_values('heat')
    ax_d.annotate('hMOF-5032952', (float(d1['work'].iloc[-3]), float(d1['recovery'].iloc[-3])),
                  xytext=(10, -14), textcoords='offset points', fontsize=6.0, ha='left',
                  bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.88, pad=0.35),
                  arrowprops=dict(arrowstyle='->', color='#000000', lw=0.6), zorder=7)
    ax_d.annotate('hMOF-5032614', (float(d2['work'].iloc[-2]), float(d2['recovery'].iloc[-2])),
                  xytext=(14, 10), textcoords='offset points', fontsize=6.0, ha='left',
                  bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.88, pad=0.35),
                  arrowprops=dict(arrowstyle='->', color='#000000', lw=0.6), zorder=7)

    cbar_d = fig.colorbar(last_lc, ax=ax_d, pad=0.02, fraction=0.048)
    cbar_d.set_label('$Q_{\\mathrm{st}}$ (kJ mol$^{-1}$)')

    ax_d.set_xlim(106, 226)
    ax_d.set_ylim(59.0, 98.5)
    ax_d.set_xlabel('Specific work (kWh t$^{-1}$)')
    ax_d.set_ylabel('CO$_2$ recovery (%)')
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.grid(True, linestyle='--', linewidth=0.32, color='#CBD5E1', alpha=0.72)
    ax_d.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', borderpad=0.28, fontsize=6.0)
    ax_d.text(-0.18, 1.05, 'd', transform=ax_d.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'Fig4_Material_Process_Disconnect.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK Fig4 (final clean & left-aligned):", out_png)


if __name__ == '__main__':
    main()
