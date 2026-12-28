"""Generate publication-grade, editorial-style static figures for the ConvBoost
Ridge Imputation project (OPP + PAMAP2 dual-dataset analysis).
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


FRAME_WISE = Path(__file__).resolve().parent
REPORT_DIR = FRAME_WISE / 'report'
DATA_DIR = REPORT_DIR / 'data'
FIG_DIR = REPORT_DIR / 'figures'

# Editorial / Academic Palette (low-saturation, high-contrast, colorblind-safe)
C_INK = '#1E242B'
C_MUTED = '#5F6B7A'
C_GRID = '#E6E9EE'
C_BG = '#FFFFFF'
C_PANEL = '#FAFBFD'

C_ZERO = '#C95A49'        # Terracotta red: fault / zero-fill degradation
C_ZERO_LIGHT = '#E6A89E'  # Light terracotta: no-cdrop zero-fill
C_RIDGE = '#235789'       # Deep academic navy: ConvBoost + Ridge
C_RIDGE_LIGHT = '#7FA6C9' # Slate blue: no-cdrop + Ridge
C_GAIN = '#1E8268'        # Jade teal: positive gain / rescued
C_CLEAN = '#364152'       # Charcoal: clean upper bound reference
C_AMBER = '#C88A2E'       # Warm ochre: highlight / secondary

# Harmonious categorical palette for activity timelines (distinct yet calm)
ACTIVITY_COLORS = [
    '#E5E8EC',  # 0: Null / Rope jumping (soft neutral or overridden for PAMAP2)
    '#4E79A7', '#F28E2B', '#59A14F', '#E15759', '#76B7B2',
    '#EDC948', '#B07AA1', '#FF9DA7', '#9C755F', '#6B8E9B',
    '#8CD17D', '#D4A6C8', '#F1CE63', '#A0CBE8', '#B6992D',
    '#2E8B57', '#D37295',
]

PAMAP2_COLORS = {
    0: '#D37295',  # 跳绳
    1: '#8E9AAF',  # 平躺
    2: '#A5B8D1',  # 静坐
    3: '#6D8EA0',  # 站立
    4: '#3D7EA6',  # 行走
    5: '#C95A49',  # 跑步
    6: '#D99B38',  # 骑行
    7: '#2E8B6E',  # 健步走
    8: '#7E6B9E',  # 上楼梯
    9: '#B388B5',  # 下楼梯
    10: '#5C9EAD', # 吸尘
    11: '#C49A6C', # 熨烫
}


def apply_editorial_style():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'Arial', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'figure.facecolor': C_BG,
        'axes.facecolor': C_BG,
        'axes.edgecolor': '#CBD2D9',
        'axes.linewidth': 0.85,
        'axes.labelcolor': C_INK,
        'axes.titlecolor': C_INK,
        'xtick.color': C_MUTED,
        'ytick.color': C_MUTED,
        'xtick.major.size': 3.5,
        'ytick.major.size': 3.5,
        'grid.color': C_GRID,
        'grid.linewidth': 0.7,
        'legend.frameon': False,
        'savefig.dpi': 300,
        'savefig.facecolor': C_BG,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.18,
    })


def clean_ax(ax, grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle='-', alpha=0.85, zorder=0)
        ax.set_axisbelow(True)


def fig1_channel_correlations():
    opp_corr = np.load(DATA_DIR / 'opp_corr_matrix.npy')
    pamap_corr = np.load(DATA_DIR / 'pamap2_corr_matrix.npy')

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={'wspace': 0.24})
    cmap = mpl.colormaps['YlGnBu']

    # OPP
    im0 = axes[0].imshow(opp_corr, cmap=cmap, vmin=0, vmax=1, aspect='equal', interpolation='nearest')
    off_opp = opp_corr[~np.eye(opp_corr.shape[0], dtype=bool)]
    high_opp = (off_opp > 0.5).mean() * 100
    axes[0].set_title('OPP 数据集（79 通道跨传感器绝对相关系数）', fontsize=11.5, fontweight='bold', pad=10, loc='left')
    axes[0].set_xlabel('传感器通道索引 (0–78)', fontsize=9.5)
    axes[0].set_ylabel('传感器通道索引 (0–78)', fontsize=9.5)
    axes[0].text(
        0.02, -0.17,
        f'非对角均值 |r| = {off_opp.mean():.2f}；强相关通道对 (|r|>0.5) 占比 {high_opp:.1f}%，通道间存在显著空间冗余',
        transform=axes[0].transAxes, fontsize=8.8, color=C_MUTED,
    )

    # PAMAP2 with physical IMU block overlays
    im1 = axes[1].imshow(pamap_corr, cmap=cmap, vmin=0, vmax=1, aspect='equal', interpolation='nearest')
    off_p = pamap_corr[~np.eye(pamap_corr.shape[0], dtype=bool)]
    high_p = (off_p > 0.5).mean() * 100
    axes[1].set_title('PAMAP2 数据集（52 通道：心率 + 三部位物理 IMU）', fontsize=11.5, fontweight='bold', pad=10, loc='left')
    axes[1].set_xlabel('传感器通道索引 (0–51)', fontsize=9.5)
    axes[1].set_ylabel('传感器通道索引 (0–51)', fontsize=9.5)

    imu_blocks = [
        (1, 17, 'Hand IMU\n(1–17)'),
        (18, 17, 'Chest IMU\n(18–34)'),
        (35, 17, 'Ankle IMU\n(35–51)'),
    ]
    for start, size, label in imu_blocks:
        rect = Rectangle((start - 0.5, start - 0.5), size, size,
                         linewidth=1.5, edgecolor='#C95A49', facecolor='none', linestyle='--')
        axes[1].add_patch(rect)
        axes[1].text(start + size / 2, start - 2.0 if start > 1 else start + size + 3.4,
                     label, ha='center', va='center', fontsize=8, fontweight='bold',
                     color='#A13B2C', bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.82))

    axes[1].text(
        0.02, -0.17,
        f'非对角均值 |r| = {off_p.mean():.2f}；强相关通道对 (|r|>0.5) 占比 {high_p:.1f}%，高相关主要聚集于同部位 IMU 内部',
        transform=axes[1].transAxes, fontsize=8.8, color=C_MUTED,
    )

    cbar = fig.colorbar(im1, ax=axes, fraction=0.024, pad=0.025, shrink=0.86)
    cbar.set_label('皮尔逊绝对相关系数 |r|', fontsize=9.5, color=C_INK)
    cbar.outline.set_linewidth(0.6)

    fig.suptitle('多传感器跨通道相关性结构：岭回归统计重构的物理基础', fontsize=13.5, fontweight='bold', y=1.02)
    out = FIG_DIR / 'fig1_channel_correlation_heatmaps.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


def fig2_dual_dataset_interaction():
    opp_sum = pd.read_csv(FRAME_WISE / 'cdrop_experiments/robustness/cdrop-ridge-interaction/summary.csv')
    opp_clean = pd.read_csv(FRAME_WISE / 'cdrop_experiments/robustness/cdrop-ridge-interaction/clean_reference.csv')
    pam_sum = pd.read_csv(FRAME_WISE / 'pamap2_experiments/robustness/cdrop-ridge-interaction/summary.csv')
    pam_imu = pd.read_csv(FRAME_WISE / 'pamap2_experiments/robustness/cdrop-ridge-interaction/physical_imu_summary.csv')
    pam_clean = pd.read_csv(FRAME_WISE / 'pamap2_experiments/robustness/cdrop-ridge-interaction/clean_reference.csv')

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), gridspec_kw={'hspace': 0.36, 'wspace': 0.22})

    # Panel A: OPP Mean Macro-F1 (2x2 interaction)
    opp_labels = ['连续 8 通道\n(10.1%)', '连续 16 通道\n(20.3%)', '分散 8 通道\n(10.1%)', '分散 16 通道\n(20.3%)']
    x = np.arange(len(opp_labels))
    w = 0.19
    ax = axes[0, 0]
    clean_ax(ax)
    bars_cfg = [
        ('off_zero_f1_pct', '消融基线：无 C-Drop（置零）', C_ZERO_LIGHT, -1.5 * w),
        ('off_ridge_f1_pct', '消融对照：无 C-Drop + 岭回归', C_RIDGE_LIGHT, -0.5 * w),
        ('on_zero_f1_pct', '论文原版：ConvBoost（置零）', C_ZERO, 0.5 * w),
        ('on_ridge_f1_pct', '本文改进：ConvBoost + 岭回归', C_RIDGE, 1.5 * w),
    ]
    for col, lbl, color, offset in bars_cfg:
        vals = opp_sum[col].values
        ax.bar(x + offset, vals, width=w, color=color, label=lbl, edgecolor='white', linewidth=0.5, zorder=3)
    # Annotate gain on ConvBoost (on_ridge - on_zero)
    for i in range(len(x)):
        v_z = opp_sum['on_zero_f1_pct'].iloc[i]
        v_r = opp_sum['on_ridge_f1_pct'].iloc[i]
        gain = v_r - v_z
        ax.text(x[i] + 1.5 * w, v_r + 0.7, f'+{gain:.1f}', ha='center', va='bottom',
                fontsize=8.3, fontweight='bold', color=C_GAIN,
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.82))
    opp_c = opp_clean['on_clean_f1_pct'].mean()
    ax.axhline(opp_c, color=C_CLEAN, linestyle='--', linewidth=1.1, zorder=4)
    ax.text(-0.42, opp_c + 0.7, f'无缺失基线 {opp_c:.1f}%', ha='left', va='bottom', fontsize=8.3, color=C_CLEAN)
    ax.set_xticks(x)
    ax.set_xticklabels(opp_labels, fontsize=9)
    ax.set_ylim(42, 77.5)
    ax.set_ylabel('Macro-F1 (%)', fontsize=9.8)
    ax.set_title('A. OPP（79 通道）：2×2 因子交互平均 Macro-F1', fontsize=11, fontweight='bold', loc='left', pad=8)

    # Panel B: OPP Worst-case F1 rescue
    ax = axes[0, 1]
    clean_ax(ax)
    w2 = 0.30
    vz = opp_sum['worst_on_zero_f1_pct'].values
    vr = opp_sum['worst_on_ridge_f1_pct'].values
    ax.bar(x - w2 / 2, vz, width=w2, color=C_ZERO, label='论文原版 ConvBoost（置零）', edgecolor='white', zorder=3)
    ax.bar(x + w2 / 2, vr, width=w2, color=C_RIDGE, label='本文改进（+ 岭回归补全）', edgecolor='white', zorder=3)
    for i in range(len(x)):
        ax.text(x[i] - w2 / 2, vz[i] + 0.8, f'{vz[i]:.1f}', ha='center', va='bottom', fontsize=8.2, color=C_MUTED)
        ax.text(x[i] + w2 / 2, vr[i] + 0.9, f'{vr[i]:.1f}\n(+{vr[i]-vz[i]:.1f})', ha='center', va='bottom',
                fontsize=8.0, fontweight='bold', color=C_GAIN,
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))
    ax.axhline(opp_c, color=C_CLEAN, linestyle='--', linewidth=1.1, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(opp_labels, fontsize=9)
    ax.set_ylim(38, 80.5)
    ax.set_ylabel('Worst-Case Macro-F1 (%)', fontsize=9.8)
    ax.set_title('B. OPP 最差故障位置兜底能力（Worst-Case）', fontsize=11, fontweight='bold', loc='left', pad=8)
    ax.legend(loc='upper left', ncol=2, fontsize=8.3, facecolor='white', framealpha=0.92)

    # Panel C: PAMAP2 Contiguous & Dispersed 2x2 interaction
    pam_cd = pam_sum[pam_sum['mask_family'].isin(['contiguous', 'dispersed'])].reset_index(drop=True)
    pam_labels = ['连续 5 通道\n(9.6%)', '连续 10 通道\n(19.2%)', '分散 5 通道\n(9.6%)', '分散 10 通道\n(19.2%)']
    ax = axes[1, 0]
    clean_ax(ax)
    for col, lbl, color, offset in bars_cfg:
        vals = pam_cd[col].values
        ax.bar(x + offset, vals, width=w, color=color, label=lbl, edgecolor='white', linewidth=0.5, zorder=3)
    for i in range(len(x)):
        v_z = pam_cd['on_zero_f1_pct'].iloc[i]
        v_r = pam_cd['on_ridge_f1_pct'].iloc[i]
        gain = v_r - v_z
        sign = '+' if gain >= 0 else ''
        ax.text(x[i] + 1.5 * w, max(v_z, v_r) + 0.6, f'{sign}{gain:.1f}', ha='center', va='bottom',
                fontsize=8.2, fontweight='bold', color=C_GAIN if gain >= 0 else C_ZERO,
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))
    pam_c = pam_clean['on_clean_f1_pct'].mean()
    ax.axhline(pam_c, color=C_CLEAN, linestyle='--', linewidth=1.1, zorder=4)
    ax.text(-0.42, pam_c + 1.15, f'无缺失基线 {pam_c:.1f}%', ha='left', va='bottom', fontsize=8.3, color=C_CLEAN)
    ax.set_xticks(x)
    ax.set_xticklabels(pam_labels, fontsize=9)
    y_min_p = max(25, float(pam_cd[['off_zero_f1_pct', 'on_zero_f1_pct']].min().min()) - 7)
    ax.set_ylim(y_min_p, min(100, pam_c + 6.5))
    ax.set_ylabel('Macro-F1 (%)', fontsize=9.8)
    ax.set_title('C. PAMAP2（52 通道）：2×2 因子交互平均 Macro-F1', fontsize=11, fontweight='bold', loc='left', pad=8)

    # Panel D: PAMAP2 Physical IMU Outage (Hand / Chest / Ankle - 17 channels each!)
    ax = axes[1, 1]
    clean_ax(ax)
    imu_order = ['hand_imu', 'chest_imu', 'ankle_imu']
    imu_names = ['手腕 IMU 掉线\n(17 通道, 32.7%)', '胸口 IMU 掉线\n(17 通道, 32.7%)', '脚踝 IMU 掉线\n(17 通道, 32.7%)']
    pam_imu_ord = pam_imu.set_index('mask_label').loc[imu_order].reset_index()
    xi = np.arange(len(imu_order))
    for col, lbl, color, offset in bars_cfg:
        vals = pam_imu_ord[col].values
        ax.bar(xi + offset, vals, width=w, color=color, label=lbl, edgecolor='white', linewidth=0.5, zorder=3)
    for i in range(len(xi)):
        v_z = pam_imu_ord['on_zero_f1_pct'].iloc[i]
        v_r = pam_imu_ord['on_ridge_f1_pct'].iloc[i]
        gain = v_r - v_z
        sign = '+' if gain >= 0 else ''
        ax.text(xi[i] + 1.5 * w, v_r + 0.85, f'{sign}{gain:.1f}', ha='center', va='bottom',
                fontsize=8.3, fontweight='bold', color=C_GAIN if gain >= 0 else C_ZERO,
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.88))
    ax.axhline(pam_c, color=C_CLEAN, linestyle='--', linewidth=1.1, zorder=4)
    ax.text(-0.42, pam_c + 0.9, f'无缺失基线 {pam_c:.1f}%', ha='left', va='bottom', fontsize=8.3, color=C_CLEAN)
    ax.set_xticks(xi)
    ax.set_xticklabels(imu_names, fontsize=9)
    y_min_i = max(15, float(pam_imu_ord[['off_zero_f1_pct', 'on_zero_f1_pct']].min().min()) - 7)
    ax.set_ylim(y_min_i, min(100, pam_c + 7.5))
    ax.set_ylabel('Macro-F1 (%)', fontsize=9.8)
    ax.set_title('D. PAMAP2 整块物理 IMU 断连测试（跨部位重构）', fontsize=11, fontweight='bold', loc='left', pad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.975),
               ncol=4, fontsize=9.2, frameon=False)
    fig.suptitle('OPP 与 PAMAP2 双数据集鲁棒性评测：C-Drop 与推理期岭回归的互补增益（3 种子均值）',
                 fontsize=13.5, fontweight='bold', y=1.02)
    out = FIG_DIR / 'fig2_interaction_benchmark.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


def plot_rescue_case(dataset_key, seg_index, scenario_key, filename, title_text):
    payload = json.loads((DATA_DIR / 'demo_payload.json').read_text(encoding='utf-8'))
    ds = payload['datasets'][dataset_key]
    seg = ds['segments'][seg_index]
    sc = seg['scenarios'][scenario_key]
    classes_zh = ds['classes_zh']
    truth = np.array(seg['truth'])
    z_pred = np.array(sc['zero_pred'])
    r_pred = np.array(sc['ridge_pred'])
    n_win = len(truth)
    step_s = seg['step_seconds']
    total_s = n_win * step_s
    wf = sc['waveforms']
    ch_list = wf['channels'][:2]  # Show top 2 reconstructed channels cleanly

    fig = plt.figure(figsize=(13.2, 10.0))
    gs = GridSpec(5, 2, figure=fig, height_ratios=[1.15, 1.15, 1.4, 0.35, 1.35], hspace=0.50, wspace=0.28)

    # Top two rows: Sensor waveforms (spanning both columns)
    for row_idx, ch_info in enumerate(ch_list):
        ax = fig.add_subplot(gs[row_idx, :])
        clean_ax(ax, grid_axis='y')
        gt = np.array(ch_info['gt'])
        rec = np.array(ch_info['ridge'])
        t_axis = np.linspace(0, total_s, len(gt))
        ax.axhline(0, color=C_ZERO, linestyle=':', linewidth=1.2, alpha=0.85,
                   label='故障置零输入 (Zero-fill = 0)' if row_idx == 0 else None)
        ax.plot(t_axis, gt, color='#52606D', linestyle='--', linewidth=1.3, alpha=0.85,
                label='真实传感器信号 (Ground Truth)' if row_idx == 0 else None)
        ax.plot(t_axis, rec, color=C_RIDGE, linewidth=1.45, alpha=0.95,
                label='岭回归实时重构信号 (Ridge Imputation)' if row_idx == 0 else None)
        ax.set_xlim(0, total_s)
        ax.set_ylabel(f'Ch {ch_info["channel"]}\n(Z-score)', fontsize=8.8)
        ax.set_title(
            f'缺失通道 #{ch_info["channel"]} 波形恢复对比  |  重构拟合度 R² = {ch_info["r2"]:.2f}，相关系数 r = {ch_info["corr"]:.2f}，RMSE = {ch_info["rmse"]:.2f}',
            fontsize=9.6, fontweight='bold', loc='left', color=C_INK, pad=6,
        )
        if row_idx == 0:
            ax.legend(loc='upper right', ncol=3, fontsize=8.4, facecolor='white', framealpha=0.92)

    # Row 3: Activity recognition timeline (3 aligned horizontal bars)
    ax_tl = fig.add_subplot(gs[2, :])
    color_map = PAMAP2_COLORS if dataset_key == 'pamap2' else {i: ACTIVITY_COLORS[i % len(ACTIVITY_COLORS)] for i in range(len(classes_zh))}
    rows_data = [
        (2, truth, '真实活动\n(Ground Truth)'),
        (1, z_pred, f'论文原版 ConvBoost\n缺失置零 ({sc["zero_acc"]:.1f}%)'),
        (0, r_pred, f'本文改进 ConvBoost\n+ 岭回归 ({sc["ridge_acc"]:.1f}%)'),
    ]
    for y_pos, seq, _ in rows_data:
        for i, cls_id in enumerate(seq):
            ax_tl.add_patch(Rectangle((i * step_s, y_pos - 0.34), step_s, 0.68,
                                      facecolor=color_map[int(cls_id)], edgecolor='none'))
            if y_pos < 2 and int(cls_id) != int(truth[i]):
                ax_tl.add_patch(Rectangle((i * step_s, y_pos - 0.34), step_s, 0.12,
                                          facecolor='#1E242B', alpha=0.65, edgecolor='none'))

    rescued = sc['rescued_indices']
    spotlight = None
    if rescued:
        best_m = -1e9
        for idx in rescued:
            t_cls = int(truth[idx])
            r_dict = dict(sc['ridge_top5'][idx])
            z_dict = dict(sc['zero_top5'][idx])
            m = r_dict.get(t_cls, 0.0) - z_dict.get(t_cls, 0.0)
            if dataset_key == 'opp' and t_cls == 0:
                m -= 0.5
            if m > best_m:
                best_m = m
                spotlight = idx
        ax_tl.axvline((spotlight + 0.5) * step_s, color=C_GAIN, linestyle='-', linewidth=2.0, zorder=5)
        x_spot = (spotlight + 0.5) * step_s
        ha_spot = 'right' if x_spot > total_s * 0.85 else ('left' if x_spot < total_s * 0.15 else 'center')
        ax_tl.text(x_spot, 2.48, f'典型救回窗口 t={spotlight*step_s:.1f}s',
                   ha=ha_spot, va='bottom', fontsize=8.6, fontweight='bold', color=C_GAIN,
                   bbox=dict(boxstyle='round,pad=0.14', fc='#E8F5F0', ec='none'))

    ax_tl.set_xlim(0, total_s)
    ax_tl.set_ylim(-0.55, 2.75)
    ax_tl.set_yticks([2, 1, 0])
    ax_tl.set_yticklabels([r[2] for r in rows_data], fontsize=8.8)
    ax_tl.set_xlabel('连续测试流时间轴 (秒)  —  色块底部深色细线表示该窗口识别错误', fontsize=8.8)
    ax_tl.set_title(
        f'连续活动识别时间轴对照  |  片段准确率: {sc["zero_acc"]:.1f}% → {sc["ridge_acc"]:.1f}%  |  成功救回 {len(rescued)} 个误判窗口',
        fontsize=10.2, fontweight='bold', loc='left', pad=8,
    )
    clean_ax(ax_tl, grid_axis=None)

    # Row 4 (dedicated spacer axis for class color legend — zero overlap!)
    ax_leg = fig.add_subplot(gs[3, :])
    ax_leg.axis('off')
    present_cls = sorted(set(truth.tolist()))
    handles = [Patch(facecolor=color_map[c], label=classes_zh[c]) for c in present_cls[:12]]
    ax_leg.legend(handles=handles, loc='center', ncol=min(len(handles), 7),
                  fontsize=8.5, frameon=False, handlelength=1.3, columnspacing=1.3)

    # Row 5: Spotlight window Top-5 probabilities comparison (Zero vs Ridge)
    if spotlight is not None:
        t_cls = int(truth[spotlight])
        for col_i, (key_p, heading, bar_col) in enumerate([
            ('zero_top5', f'论文原版 ConvBoost（缺失置零）— 误判', C_ZERO),
            ('ridge_top5', f'本文改进（+ 岭回归补全）— 准确命中「{classes_zh[t_cls]}」', C_RIDGE),
        ]):
            ax_p = fig.add_subplot(gs[4, col_i])
            clean_ax(ax_p, grid_axis='x')
            top5 = sc[key_p][spotlight][::-1]
            lbls = [classes_zh[c] for c, _ in top5]
            probs = [p * 100 for _, p in top5]
            colors = [C_GAIN if c == t_cls else ('#CBD2D9' if col_i == 1 else bar_col) for c, _ in top5]
            ax_p.barh(range(len(top5)), probs, color=colors, height=0.62, edgecolor='white')
            for yi, (c, p) in enumerate(top5):
                tag = ' ★ 真实活动' if c == t_cls else ''
                ax_p.text(p * 100 + 1.2, yi, f'{p*100:.1f}%{tag}', va='center', fontsize=8.3,
                          fontweight='bold' if c == t_cls else 'normal',
                          color=C_GAIN if c == t_cls else C_INK)
            ax_p.set_yticks(range(len(top5)))
            ax_p.set_yticklabels(lbls, fontsize=8.6)
            ax_p.set_xlim(0, 118)
            ax_p.set_xlabel('预测置信度 (%)', fontsize=8.8)
            ax_p.set_title(heading, fontsize=9.5, fontweight='bold', loc='left',
                           color=C_ZERO if col_i == 0 else C_RIDGE, pad=5)

    fig.suptitle(title_text, fontsize=13, fontweight='bold', y=0.995)
    out = FIG_DIR / filename
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


def fig4_per_class_dumbbell():
    df = pd.read_csv(DATA_DIR / 'per_class_f1.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.8), gridspec_kw={'wspace': 0.34})

    specs = [
        ('OPP', 'dispersed_16', 'A. OPP 分活动类别 F1 恢复（分散缺失 16 通道）', axes[0]),
        ('PAMAP2', 'ankle_imu', 'B. PAMAP2 分活动类别 F1 恢复（整块脚踝 IMU 掉线, 17 通道）', axes[1]),
    ]
    for ds_name, scen, title, ax in specs:
        clean_ax(ax, grid_axis='x')
        sub = df[(df['dataset'] == ds_name) & (df['scenario'] == scen)].groupby(
            ['class_id', 'class_name'], as_index=False
        )[['zero_f1', 'ridge_f1']].mean()
        sub['gain'] = sub['ridge_f1'] - sub['zero_f1']
        sub = sub.sort_values('gain', ascending=True).reset_index(drop=True)

        y = np.arange(len(sub))
        for i, row in sub.iterrows():
            col = C_GAIN if row['gain'] >= 0 else C_ZERO
            ax.plot([row['zero_f1'], row['ridge_f1']], [i, i], color=col, linewidth=2.2, alpha=0.8, zorder=2)
            # Small directional annotation
            pos_x = max(row['zero_f1'], row['ridge_f1']) + 1.5
            sign = '+' if row['gain'] >= 0 else ''
            ax.text(pos_x, i, f'{sign}{row["gain"]:.1f} pp', va='center', fontsize=8.0,
                    fontweight='bold' if abs(row['gain']) >= 5 else 'normal',
                    color=C_GAIN if row['gain'] >= 0 else C_ZERO)

        ax.scatter(sub['zero_f1'], y, color=C_ZERO, s=46, zorder=4, label='论文原版 ConvBoost（缺失置零）')
        ax.scatter(sub['ridge_f1'], y, color=C_RIDGE, s=52, zorder=5, label='本文改进：ConvBoost + 推理期岭回归')
        ax.set_yticks(y)
        ax.set_yticklabels(sub['class_name'], fontsize=8.8)
        ax.set_xlim(0, 118)
        ax.set_xlabel('Macro-F1 (%)（3 种子均值）', fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight='bold', loc='left', pad=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.965), ncol=2, fontsize=9.5)
    fig.suptitle('分活动类别鲁棒性增益哑铃图：绝大多数具体行为识别得到显著修复', fontsize=13.2, fontweight='bold', y=1.01)
    out = FIG_DIR / 'fig4_per_class_f1_gain.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


def main():
    apply_editorial_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_channel_correlations()
    fig2_dual_dataset_interaction()
    plot_rescue_case(
        'opp', 0, 'dispersed_16',
        'fig3a_opp_rescue_case.png',
        'OPP 端到端故障恢复案例（分散缺失 16 通道）：信号重构波形与活动识别时间轴对照',
    )
    plot_rescue_case(
        'pamap2', 0, 'ankle_imu',
        'fig3b_pamap2_rescue_case.png',
        'PAMAP2 整块脚踝 IMU 掉线恢复案例（17 通道, 32.7%）：跨身体部位重构与实时活动识别',
    )
    fig4_per_class_dumbbell()
    print('All figures generated successfully.')


if __name__ == '__main__':
    main()
