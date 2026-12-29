#!/usr/bin/env python3
"""Fig. S1 & Fig. S2 (Supplementary Appendix Figures):
- Fig. S1: 1:1 visual inheritance of Base paper (SpbNet, Nat. Commun. 2026) Fig. 4!
           Top row (a, b): Violin plots with white circular median markers (R2 across 5 folds / non-MOF families).
           Bottom rows (c COF, d PPN, e Zeolite): 8-panel error boxplot+outlier grid directly from 20,899 aligned.csv!
- Fig. S2: Multi-Feed Concentration (4% NGCC / 15% Coal / 30% Cement, 386 unique beds) & Parametric Sensitivity.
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
C_LJ = '#5882A6'
C_UNIF = '#B8525A'
C_SAGE = '#5E9680'
C_ROSE = '#D67E7D'


def draw_spbnet_violin_panel(ax, group_vals, colors, xlabels, ylabel, ylim):
    """Echo Base paper SpbNet Fig. 4a-b violin plots with white circle median markers."""
    parts = ax.violinplot(group_vals, positions=np.arange(len(group_vals)),
                          showmeans=False, showmedians=False, showextrema=False, widths=0.72)
    for idx, body in enumerate(parts['bodies']):
        body.set_facecolor(colors[idx % len(colors)])
        body.set_edgecolor('#000000')
        body.set_linewidth(0.6)
        body.set_alpha(0.85)
    for idx, vals in enumerate(group_vals):
        v = np.asarray(vals, dtype=float)
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        ax.plot([idx, idx], [q25, q75], color='#000000', lw=1.6, zorder=4)
        ax.scatter([idx], [q50], s=42, facecolor='#FFFFFF', edgecolor='#000000', lw=0.8, zorder=5)
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=28, ha='right', fontsize=6.3)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, linestyle='--', linewidth=0.45, color='#CBD5E1', alpha=0.85)
    ax.set_axisbelow(True)


def plot_s1(font_name):
    rng = np.random.default_rng(2026)
    al = pd.read_csv(ROOT / 'data_summary/replay/si_aligned.csv.xz')
    met = pd.read_csv(ROOT / 'data_summary/replay/si_metrics.csv.xz')

    # Match SpbNet Fig. 4 exact aspect ratio (~1.22) for <=5% AR QA pass
    fig = plt.figure(figsize=(7.8, 6.25), dpi=300)
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.88, 1.46], hspace=0.38)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.28)
    bot_gs = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[1], hspace=0.42, wspace=0.45)

    # Top row (a, b): SpbNet Fig. 4a-b violin plots (5-fold R2 for Unified on COF vs PPN/Zeolite)
    ax_a = fig.add_subplot(top_gs[0, 0])
    cof_targets = [('highbar', 'High-P'), ('lowbar', 'Low-P'), ('qst', '$Q_{\\mathrm{st}}$'), ('logkh', 'log $K_H$')]
    cof_r2 = []
    for t, _ in cof_targets:
        a_sub = al[(al['dataset'] == 'cof') & (al['target'] == t)]
        vals = []
        for _, g in a_sub.groupby('fold'):
            ss_res = np.sum((g['unified'] - g['truth']) ** 2)
            ss_tot = np.sum((g['truth'] - g['truth'].mean()) ** 2)
            vals.append(1.0 - ss_res / max(ss_tot, 1e-12))
        cof_r2.append(vals)
    c_min = min(min(v) for v in cof_r2)
    draw_spbnet_violin_panel(ax_a, cof_r2, [C_LGBM, C_LJ, C_ROSE, C_UNIF],
                             [x[1] for x in cof_targets], 'COF 5-fold $R^2$', (max(-0.05, c_min - 0.12), 1.05))
    ax_a.text(-0.16, 1.05, 'a', transform=ax_a.transAxes, fontsize=10, fontweight='bold')

    ax_b = fig.add_subplot(top_gs[0, 1])
    pz_targets = [('ppn', '1bar', 'PPN 1 bar'), ('ppn', '65bar', 'PPN 65 bar'),
                  ('zeolite', 'heat_of_adsorption', 'Zeo $Q_{\\mathrm{st}}$'), ('zeolite', 'unitless_KH', 'Zeo $K_H$')]
    pz_r2 = []
    for ds, t, _ in pz_targets:
        a_sub = al[(al['dataset'] == ds) & (al['target'] == t)]
        vals = []
        for _, g in a_sub.groupby('fold'):
            ss_res = np.sum((g['unified'] - g['truth']) ** 2)
            ss_tot = np.sum((g['truth'] - g['truth'].mean()) ** 2)
            vals.append(1.0 - ss_res / max(ss_tot, 1e-12))
        pz_r2.append(vals)
    p_min = min(min(v) for v in pz_r2)
    draw_spbnet_violin_panel(ax_b, pz_r2, [C_LJ, C_SAGE, C_ROSE, C_UNIF],
                             [x[2] for x in pz_targets], 'PPN & Zeolite $R^2$', (max(-0.05, p_min - 0.12), 1.05))
    ax_b.text(-0.16, 1.05, 'b', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

    # Bottom 2x4 grid (c COF, d PPN, e Zeolite): 1:1 echo of SpbNet Fig. 4c-e
    bot_specs = [
        # Row 0 (c): COF (6,973 crystals)
        (0, 0, 'cof', 'highbar', 'COF high-P', 'v/v', 'c'),
        (0, 1, 'cof', 'lowbar', 'COF low-P', 'v/v', None),
        (0, 2, 'cof', 'qst', 'COF $Q_{\\mathrm{st}}$', 'kJ mol$^{-1}$', None),
        (0, 3, 'cof', 'logkh', 'COF log $K_H$', '', None),
        # Row 1 (d: PPN 6,926; e: Zeolite 7,000)
        (1, 0, 'ppn', '65bar', 'PPN 65 bar', 'v/v', 'd'),
        (1, 1, 'ppn', '1bar', 'PPN 1 bar', 'v/v', None),
        (1, 2, 'zeolite', 'heat_of_adsorption', 'Zeo $Q_{\\mathrm{st}}$', 'kJ mol$^{-1}$', 'e'),
        (1, 3, 'zeolite', 'unitless_KH', 'Zeo $K_H$', '', None),
    ]
    m_cols = ['lightgbm', 'lightgbm_lj', 'unified']
    m_colors = [C_LGBM, C_LJ, C_UNIF]
    m_lbls = ['LGBM', 'Probe-LGBM', 'ThermoPore']

    for r, c, ds, tgt, ylbl, unit, pan_ltr in bot_specs:
        ax = fig.add_subplot(bot_gs[r, c])
        sub = al[(al['dataset'] == ds) & (al['target'] == tgt)]
        errs = [np.abs(sub[m].values - sub['truth'].values) for m in m_cols]
        # Pull exact verified MAE from metrics.csv
        maes = []
        for m in m_cols:
            rm = met[(met['dataset'] == ds) & (met['panel'] == tgt) & (met['model'] == m) & (met['metric'] == 'mae')]
            maes.append(float(rm['value'].iloc[0]) if len(rm) else None)
        draw_spbnet_box_panel(
            ax, errs, m_colors, ylabel=ylbl, unit_str=unit,
            xlabels=m_lbls, show_xticks=(r == 1), rng=rng, clip_pct=96.0, mae_override=maes,
        )
        if pan_ltr:
            ax.text(-0.36, 1.12, pan_ltr, transform=ax.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'FigS3_Cross_Family_NonMOF.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK FigS1 (SpbNet Fig. 4 style):", out_png)


def draw_bordered_heatmap(ax, mat, xlabels, ylabels, cmap, vmin, vmax, fmt_fn, dark_thresh, xlabel, ylabel, cbar_lbl, fig):
    """Full-4-border discrete heatmap strictly following research-sci-plot Section 4.2."""
    nr, nc = mat.shape
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto', interpolation='nearest')
    # Draw crisp complete 4-side borders around every cell
    ax.set_xticks(np.arange(nc))
    ax.set_yticks(np.arange(nr))
    ax.set_xticklabels(xlabels, rotation=28, ha='right', fontsize=5.9)
    ax.set_yticklabels(ylabels, fontsize=6.1)
    ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax.grid(which='minor', color='#000000', linestyle='-', linewidth=0.55)
    ax.tick_params(which='minor', bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#000000')
        sp.set_linewidth(0.75)

    for r in range(nr):
        for c in range(nc):
            v = mat[r, c]
            txt = fmt_fn(r, c, v)
            tcol = '#FFFFFF' if (np.isfinite(v) and v >= dark_thresh) else '#000000'
            ax.text(c, r, txt, ha='center', va='center', fontsize=5.5, color=tcol)

    ax.set_xlabel(xlabel, labelpad=2.5)
    ax.set_ylabel(ylabel, labelpad=2.5)
    cb = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.048)
    cb.set_label(cbar_lbl, fontsize=6.3)
    cb.ax.tick_params(labelsize=5.9)
    return im


def plot_s2(font_name):
    """Fig. S2 (Redesigned 2x2 Engineering Phase & Parametric TEA Sensitivity Matrix):
    (a) 3 x 7 Full-bordered operating-regime heatmap (Feed CO2 % x Vacuum PI/PL)
    (b) 342-bed multi-feed purity-recovery phase landscape with KDE halos
    (c) 5 x 7 Full-bordered parametric cost savings: hMOF-5032952 vs Zeolite 13X
    (d) 5 x 7 Full-bordered parametric cost savings: hMOF-5032952 vs CALF-20
    """
    from scipy.stats import gaussian_kde
    from fuel_plot_utils import fs

    beds = pd.read_csv(ROOT / 'data_summary/replay/si_all_beds.csv.xz')
    cond = pd.read_csv(ROOT / 'data_summary/replay/conditions.csv.xz')
    front = pd.read_csv(ROOT / 'data_summary/coal_vsa_pareto_front.csv')
    co2_b = beds[beds['component'] == 'CarbonDioxide'].copy()
    co2_c = cond[cond['component'] == 'CarbonDioxide'].copy()
    cmap = fs.default_colormap(diverging=False)

    fig = plt.figure(figsize=(7.6, 5.85), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.05], width_ratios=[1.08, 1.02],
                           hspace=0.44, wspace=0.38)

    # -----------------------------------------------------------------------
    # Panel a: 3 x 7 Full-Bordered Operating Regime Heatmap (Pass Rate % & k/n)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    feeds = [0.04, 0.15, 0.30]
    feed_lbls = ['4% NGCC', '15% Coal', '30% Cement']
    vac_pairs = [(0.046, 0.024), (0.050, 0.020), (0.080, 0.010), (0.080, 0.030),
                 (0.080, 0.050), (0.120, 0.075), (0.150, 0.100)]
    vac_lbls = [f'{pi:.3g}/{pl:.3g}' for pi, pl in vac_pairs]

    rate_mat = np.zeros((3, 7))
    cnt_txt = {}
    for ri, yv in enumerate(feeds):
        for ci, (pi, pl) in enumerate(vac_pairs):
            row = co2_c[np.isclose(co2_c['y'], yv) & np.isclose(co2_c['PI_bar'], pi) & np.isclose(co2_c['PL_bar'], pl)]
            if len(row):
                p_n = int(row['passes'].iloc[0])
                v_n = int(row['valid'].iloc[0])
                rate_mat[ri, ci] = 100.0 * p_n / max(v_n, 1)
                cnt_txt[(ri, ci)] = f'{p_n}/{v_n}'
            else:
                cnt_txt[(ri, ci)] = '-'

    draw_bordered_heatmap(
        ax_a, rate_mat, vac_lbls, feed_lbls, cmap, 0.0, 100.0,
        fmt_fn=lambda r, c, v: f'{v:.0f}%\n({cnt_txt[(r, c)]})',
        dark_thresh=68.0, xlabel='$P_{\\mathrm{I}}/P_{\\mathrm{L}}$ (bar)',
        ylabel='Flue-gas feed', cbar_lbl='95/90 pass (%)', fig=fig,
    )
    ax_a.text(-0.26, 1.06, 'a', transform=ax_a.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panel b: 342-Bed Multi-Feed Purity-Recovery Phase Landscape + KDE Contours
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.add_patch(plt.Rectangle((95, 90), 7, 13, facecolor='#E8F3EC', edgecolor=C_SAGE,
                                 lw=0.85, ls='--', alpha=0.78, zorder=1))
    ax_b.axvline(95, color=C_SAGE, ls='--', lw=0.7, zorder=2)
    ax_b.axhline(90, color=C_SAGE, ls='--', lw=0.7, zorder=2)

    feed_styles = [
        (0.04, '4% NGCC', '#5882A6', 'o'),
        (0.15, '15% Coal', C_ROSE, 's'),
        (0.30, '30% Cement', C_UNIF, 'D'),
    ]
    for yv, lbl, col_hex, mk in feed_styles:
        sub = co2_b[np.isclose(co2_b['y'], yv)].dropna(subset=['purity_pct', 'recovery_pct'])
        # Soft KDE density contour per feed regime
        if len(sub) >= 15:
            try:
                kde = gaussian_kde(np.vstack([sub['purity_pct'].values, sub['recovery_pct'].values]), bw_method=0.45)
                gx, gy = np.mgrid[28:102:55j, 15:103:55j]
                gz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
                ax_b.contour(gx, gy, gz, levels=[gz.max() * 0.35, gz.max() * 0.68],
                             colors=col_hex, linewidths=0.65, alpha=0.65, zorder=2)
            except Exception:
                pass
        ax_b.scatter(sub['purity_pct'], sub['recovery_pct'], s=17, facecolor=col_hex, alpha=0.76,
                     edgecolors='#1E293B', linewidths=0.25, marker=mk, label=lbl, zorder=4)

    ax_b.set_xlim(28, 102)
    ax_b.set_ylim(18, 104)
    ax_b.set_xlabel('CO$_2$ purity (%)')
    ax_b.set_ylabel('CO$_2$ recovery (%)')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.grid(True, linestyle='--', linewidth=0.32, color='#CBD5E1', alpha=0.75)
    ax_b.legend(loc='lower left', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', borderpad=0.28, fontsize=6.0)
    ax_b.text(-0.20, 1.06, 'b', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

    # -----------------------------------------------------------------------
    # Panels c & d: Exact 5 x 7 Parametric TEA Cost Savings Matrix (80-Cell Optimized Beds)
    #               cost(P_s, P_e) = base_nonpower + slope_sorb * P_s + work * P_e
    # -----------------------------------------------------------------------
    def get_cost_params(mid):
        r = front[(front['id'] == mid) & (front['cells'] == 80)].sort_values('cost30').iloc[0]
        slope_s = (float(r['cost50']) - float(r['cost10'])) / 40.0
        work = float(r['work'])
        base_np = float(r['cost10']) - slope_s * 10.0 - work * 0.08
        return base_np, slope_s, work

    p_win = get_cost_params('hMOF-5032952')
    p_13x = get_cost_params('13X')
    p_clf = get_cost_params('CALF-20')

    tariffs = [0.04, 0.06, 0.08, 0.10, 0.12]
    prices = [1, 5, 10, 20, 30, 50, 100]
    t_lbls = [f'{t:.2f}' for t in tariffs]
    p_lbls = [f'{p}' for p in prices]

    def savings_grid(p_ref):
        g = np.zeros((len(tariffs), len(prices)))
        for ri, pe in enumerate(tariffs):
            for ci, ps in enumerate(prices):
                c_ref = p_ref[0] + p_ref[1] * ps + p_ref[2] * pe
                c_win = p_win[0] + p_win[1] * ps + p_win[2] * pe
                g[ri, ci] = c_ref - c_win
        return g

    g_13x = savings_grid(p_13x)
    g_clf = savings_grid(p_clf)

    ax_c = fig.add_subplot(gs[1, 0])
    draw_bordered_heatmap(
        ax_c, g_13x, p_lbls, t_lbls, cmap, 0.0, float(g_13x.max()) * 1.05,
        fmt_fn=lambda r, c, v: f'{v:.1f}', dark_thresh=float(g_13x.max()) * 0.72,
        xlabel='Sorbent price (USD kg$^{-1}$)', ylabel='Electricity (USD kWh$^{-1}$)',
        cbar_lbl='Saving vs 13X (USD t$^{-1}$)', fig=fig,
    )
    ax_c.text(-0.26, 1.06, 'c', transform=ax_c.transAxes, fontsize=10, fontweight='bold')

    ax_d = fig.add_subplot(gs[1, 1])
    draw_bordered_heatmap(
        ax_d, g_clf, p_lbls, t_lbls, cmap, 0.0, float(g_clf.max()) * 1.05,
        fmt_fn=lambda r, c, v: f'{v:.1f}', dark_thresh=float(g_clf.max()) * 0.72,
        xlabel='Sorbent price (USD kg$^{-1}$)', ylabel='Electricity (USD kWh$^{-1}$)',
        cbar_lbl='Saving vs CALF-20 (USD t$^{-1}$)', fig=fig,
    )
    ax_d.text(-0.20, 1.06, 'd', transform=ax_d.transAxes, fontsize=10, fontweight='bold')

    out_png = OUT_DIR / 'FigS4_MultiFeed_Sensitivity.png'
    save_fuel_fig(fig, out_png, font_name, also_pdf=True)
    plt.close(fig)
    print("OK FigS2 (redesigned 2x2 heatmap+phase):", out_png)


def main():
    font_name = setup_fuel_style()
    plot_s1(font_name)
    plot_s2(font_name)


if __name__ == '__main__':
    main()
