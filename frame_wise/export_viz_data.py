"""Export real model inference traces, waveforms, and per-class metrics for
publication-grade static figures and the interactive visual demonstration.
"""
from argparse import Namespace
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from compare_pamap2_ridge_interaction import (
    EXPERIMENT as PAMAP2_EXPERIMENT,
    PHYSICAL_IMU_MASKS,
    SETTINGS as PAMAP2_SETTINGS,
    dispersed_masks_pamap2,
    load_epoch_pamap2,
    ranked_ensemble_pamap2,
)
from compare_ridge_imputation import fixed_ensemble
from compare_robust_selection import load_epoch, probabilities
from compare_unseen_ridge_masks import dispersed_masks, prepare_inputs
from data.data_loader import HARDataLoader
from evaluate_cdrop_robustness import (
    EXPERIMENT as OPP_EXPERIMENT,
    FRAME_WISE,
    SETTINGS as OPP_SETTINGS,
    mask_cases,
)
from models.model import select_model
from ridge_imputer import RidgeImputer


OPP_CLASSES = [
    'Null / 背景',
    'Open Door 1 / 开门1',
    'Open Door 2 / 开门2',
    'Close Door 1 / 关门1',
    'Close Door 2 / 关门2',
    'Open Fridge / 开冰箱',
    'Close Fridge / 关冰箱',
    'Open Dishwasher / 开洗碗机',
    'Close Dishwasher / 关洗碗机',
    'Open Drawer 1 / 开抽屉1',
    'Close Drawer 1 / 关抽屉1',
    'Open Drawer 2 / 开抽屉2',
    'Close Drawer 2 / 关抽屉2',
    'Open Drawer 3 / 开抽屉3',
    'Close Drawer 3 / 关抽屉3',
    'Clean Table / 擦桌子',
    'Drink from Cup / 喝水',
    'Toggle Switch / 按开关',
]

OPP_CLASSES_ZH = [
    '背景/无手势', '开门 1', '开门 2', '关门 1', '关门 2',
    '开冰箱', '关冰箱', '开洗碗机', '关洗碗机',
    '开抽屉 1', '关抽屉 1', '开抽屉 2', '关抽屉 2', '开抽屉 3', '关抽屉 3',
    '擦桌子', '端杯喝水', '按开关',
]

PAMAP2_CLASSES_ZH = [
    '跳绳', '平躺', '静坐', '站立', '行走', '跑步',
    '骑行', '健步走', '上楼梯', '下楼梯', '吸尘', '熨烫',
]

PAMAP2_CLASSES_EN = [
    'Rope Jumping', 'Lying', 'Sitting', 'Standing', 'Walking', 'Running',
    'Cycling', 'Nordic Walking', 'Ascending Stairs', 'Descending Stairs',
    'Vacuum Cleaning', 'Ironing',
]


def topk_compact(probs_2d, k=5):
    """Return compact list of [[cls_idx, prob_rounded], ...] per window."""
    result = []
    for row in probs_2d:
        idx = np.argsort(-row)[:k]
        result.append([[int(c), round(float(row[c]), 4)] for c in idx])
    return result


@torch.inference_mode()
def run_ensemble_probs(model, run, epochs, seed, candidates, n_classes, loader_fn):
    device = candidates[0].device
    n_windows = len(candidates[0])
    totals = torch.zeros((len(candidates), n_windows, n_classes), dtype=torch.float64, device=device)
    for epoch in epochs:
        loader_fn(model, run, epoch, seed)
        totals += probabilities(model, candidates)
    return (totals / len(epochs)).cpu().numpy()


def extract_continuous_waveforms(raw_windows, step, missing_channels, imputer, start_w, end_w, max_channels=4):
    """Stitch non-overlapping samples from sliding windows for clean waveform plotting."""
    seg = raw_windows[start_w:end_w]  # (W, win_size, C)
    # Use the last `step` samples of each window so stitched timeline aligns with window labels
    stitched = seg[:, -step:, :].reshape(-1, seg.shape[2])  # (W*step, C)
    observed, weights, bias = imputer.coefficients(missing_channels)
    reconstructed = stitched[:, observed] @ weights + bias  # (T, len(missing))

    # Pick top representative channels by variance and reconstruction correlation
    channel_stats = []
    for local_i, ch in enumerate(missing_channels):
        gt = stitched[:, ch]
        rec = reconstructed[:, local_i]
        mse = float(np.mean((gt - rec) ** 2))
        var = float(np.var(gt))
        r2 = float(1.0 - mse / max(var, 1e-8))
        corr = float(np.corrcoef(gt, rec)[0, 1]) if np.std(gt) > 1e-6 and np.std(rec) > 1e-6 else 0.0
        channel_stats.append((local_i, int(ch), r2, corr, float(np.sqrt(mse)), var))

    # Sort to pick interesting channels with noticeable signal activity and good/varied reconstruction
    active = [s for s in channel_stats if s[5] > 0.15]
    if len(active) < max_channels:
        active = channel_stats
    active_sorted = sorted(active, key=lambda x: x[2], reverse=True)
    # Pick best, 2nd best, median, and a harder channel for honest visualization
    if len(active_sorted) <= max_channels:
        chosen = active_sorted
    else:
        idxs = np.linspace(0, len(active_sorted) - 1, max_channels).round().astype(int)
        chosen = [active_sorted[i] for i in idxs]

    # Downsample slightly for lightweight smooth JSON (at most ~600 points)
    total_pts = len(stitched)
    stride = max(1, total_pts // 480)
    waveforms = []
    for local_i, ch, r2, corr, rmse, _ in chosen:
        waveforms.append({
            'channel': ch,
            'r2': round(r2, 3),
            'corr': round(corr, 3),
            'rmse': round(rmse, 3),
            'gt': [round(float(v), 3) for v in stitched[::stride, ch]],
            'ridge': [round(float(v), 3) for v in reconstructed[::stride, local_i]],
        })
    return {
        'stride': stride,
        'total_samples': total_pts,
        'samples_per_window': step,
        'all_missing_r2_mean': round(float(np.mean([s[2] for s in channel_stats])), 3),
        'channels': waveforms,
    }


def find_best_segment(truth, zero_pred, ridge_pred, win_len=120, min_classes=4, prefer_non_null=False, step=10):
    best_score = -1e9
    best_start = 0
    for s in range(0, len(truth) - win_len, step):
        t_seg = truth[s:s + win_len]
        z_seg = zero_pred[s:s + win_len]
        r_seg = ridge_pred[s:s + win_len]
        uniq = set(t_seg.tolist())
        if prefer_non_null:
            uniq.discard(0)
        if len(uniq) < min_classes:
            continue
        rescued = int(np.sum((z_seg != t_seg) & (r_seg == t_seg)))
        regressed = int(np.sum((z_seg == t_seg) & (r_seg != t_seg)))
        net_rescue = rescued - regressed
        r_acc = float(np.mean(r_seg == t_seg))
        non_null_bonus = float(np.mean(t_seg != 0)) * 20.0 if prefer_non_null else 0.0
        score = net_rescue * 2.0 + len(uniq) * 3.0 + r_acc * 15.0 + non_null_bonus
        if score > best_score:
            best_score = score
            best_start = s
    return best_start, best_start + win_len


@torch.inference_mode()
def export_opp(device, report_dir):
    print('Exporting OPP visualization data...', flush=True)
    args = Namespace(**OPP_SETTINGS)
    data = HARDataLoader(args)
    model = select_model(data, args, device).to(device).eval()
    imputer = RidgeImputer.fit(data.train_x)
    corr_matrix = np.abs(np.corrcoef(data.train_x.astype(np.float64), rowvar=False))
    np.save(report_dir / 'opp_corr_matrix.npy', corr_matrix.astype(np.float32))

    loader = data.test_data()
    n_windows = len(loader) * args.batch_size
    raw_windows = loader.dataset.samples[:n_windows]
    inputs = torch.from_numpy(raw_windows).to(device)
    truth = loader.dataset.labels[:n_windows]

    # Pick representative masks: contiguous-8, contiguous-16 (hardest/most dramatic), dispersed-8, dispersed-16
    contig_cases = mask_cases(data.DB, 5)[1:]
    disp_cases = dispersed_masks(data.DB)

    # From existing per_mask.csv find the contiguous-16 mask with highest ridge rescue on fixed
    opp_inter = pd.read_csv(FRAME_WISE / 'cdrop_experiments/robustness/cdrop-ridge-interaction/per_mask.csv')
    c16_best = opp_inter[(opp_inter['mask_family'] == 'contiguous') & (opp_inter['masked_channels'] == 16)]
    c16_id = int(c16_best.groupby('missing_0based')['ridge_gain_on_pp'].mean().idxmax().split()[0])
    c8_best = opp_inter[(opp_inter['mask_family'] == 'contiguous') & (opp_inter['masked_channels'] == 8)]
    c8_id = int(c8_best.groupby('missing_0based')['ridge_gain_on_pp'].mean().idxmax().split()[0])

    scenarios = [
        ('contiguous_8', '连续缺失 8 通道 (10.1%)', tuple(range(c8_id, c8_id + 8))),
        ('contiguous_16', '连续缺失 16 通道 (20.3%)', tuple(range(c16_id, c16_id + 16))),
        ('dispersed_8', '分散缺失 8 通道 (10.1%)', disp_cases[0]),
        ('dispersed_16', '分散缺失 16 通道 (20.3%)', disp_cases[5]),
    ]

    # Precompute all candidate tensors once on CPU and transfer per candidate to keep VRAM low
    scen_tensors = {}
    for key, label, missing in scenarios:
        masked, filled = prepare_inputs(inputs, missing, imputer.coefficients(missing))
        scen_tensors[key] = (masked.cpu(), filled.cpu())

    per_class_rows = []
    demo_probs = {}
    for seed in (42, 43, 44):
        run, epochs = fixed_ensemble(FRAME_WISE / 'cdrop_experiments', seed)
        active_keys = [k for k, _, _ in scenarios] if seed == 42 else ['dispersed_16']
        totals = {'clean': torch.zeros((n_windows, data.n_classes), dtype=torch.float64, device=device)}
        for k in active_keys:
            totals[f'{k}_z'] = torch.zeros((n_windows, data.n_classes), dtype=torch.float64, device=device)
            totals[f'{k}_r'] = torch.zeros((n_windows, data.n_classes), dtype=torch.float64, device=device)

        for epoch in epochs:
            load_epoch(model, run, epoch, seed)
            totals['clean'] += probabilities(model, [inputs])[0]
            for k in active_keys:
                m_cpu, f_cpu = scen_tensors[k]
                totals[f'{k}_z'] += probabilities(model, [m_cpu.to(device)])[0]
                totals[f'{k}_r'] += probabilities(model, [f_cpu.to(device)])[0]

        clean_p = (totals['clean'] / len(epochs)).cpu().numpy()
        clean_f1s = 100.0 * f1_score(truth, clean_p.argmax(1), labels=list(range(data.n_classes)), average=None, zero_division=0)
        for c in range(data.n_classes):
            per_class_rows.append(dict(dataset='OPP', seed=seed, scenario='clean', class_id=c,
                                       class_name=OPP_CLASSES_ZH[c], zero_f1=clean_f1s[c], ridge_f1=clean_f1s[c]))

        for key, label, missing in scenarios:
            if key not in active_keys:
                continue
            z_p = (totals[f'{key}_z'] / len(epochs)).cpu().numpy()
            r_p = (totals[f'{key}_r'] / len(epochs)).cpu().numpy()
            if seed == 42:
                demo_probs[key] = (z_p, r_p, missing, label)
            if key == 'dispersed_16':
                z_f1s = 100.0 * f1_score(truth, z_p.argmax(1), labels=list(range(data.n_classes)), average=None, zero_division=0)
                r_f1s = 100.0 * f1_score(truth, r_p.argmax(1), labels=list(range(data.n_classes)), average=None, zero_division=0)
                for c in range(data.n_classes):
                    per_class_rows.append(dict(dataset='OPP', seed=seed, scenario=key, class_id=c,
                                               class_name=OPP_CLASSES_ZH[c], zero_f1=z_f1s[c], ridge_f1=r_f1s[c]))
        if seed == 42:
            demo_probs['clean'] = clean_p

    # Pick two compelling 100-window segments (~53 seconds each)
    z16_pred = demo_probs['dispersed_16'][0].argmax(1)
    r16_pred = demo_probs['dispersed_16'][1].argmax(1)
    s1_start, s1_end = find_best_segment(truth, z16_pred, r16_pred, win_len=100, min_classes=7, prefer_non_null=True, step=10)
    # Curate 6 diverse, non-overlapping 100-window (~53s) real kitchen streams
    opp_seg_specs = [
        ('opp_kitchen_flow', '厨房高频综合交互（开门 / 抽屉 / 洗碗机等 13 类）', s1_start, s1_end),
        ('opp_fridge_prep', '冰箱存取与台面整理（开冰箱 / 抽屉 / 擦桌子）', 200, 300),
        ('opp_drink_table', '日常端杯喝水与桌面清理（喝水 / 擦桌子 / 洗碗机）', 7000, 7100),
        ('opp_drawers_seq', '多组抽屉与橱柜连续开关（13 类密集手势）', 4300, 4400),
        ('opp_switch_door', '照明开关与电器操作（按开关 / 关门 / 开冰箱）', 1800, 1900),
        ('opp_drink_cabinet', '饮水与储物柜交替（喝水 / 洗碗机 / 开关抽屉）', 5400, 5500),
    ]
    segments_out = []
    for seg_id, seg_name, a, b in opp_seg_specs:
        t_seg = truth[a:b]
        clean_seg = demo_probs['clean'][a:b]
        scen_dict = {
            'clean': {
                'label': '无传感器缺失（完整 79 通道）',
                'missing_channels': [],
                'zero_pred': clean_seg.argmax(1).tolist(),
                'ridge_pred': clean_seg.argmax(1).tolist(),
                'zero_top5': topk_compact(clean_seg, 5),
                'ridge_top5': topk_compact(clean_seg, 5),
                'zero_acc': round(100.0 * float(np.mean(clean_seg.argmax(1) == t_seg)), 2),
                'ridge_acc': round(100.0 * float(np.mean(clean_seg.argmax(1) == t_seg)), 2),
                'rescued_indices': [],
                'waveforms': None,
            }
        }
        for key, label, missing in scenarios:
            z_p, r_p, _, _ = demo_probs[key]
            z_seg, r_seg = z_p[a:b], r_p[a:b]
            zp_cls, rp_cls = z_seg.argmax(1), r_seg.argmax(1)
            rescued = np.where((zp_cls != t_seg) & (rp_cls == t_seg))[0].tolist()
            scen_dict[key] = {
                'label': label,
                'missing_channels': list(missing),
                'zero_pred': zp_cls.tolist(),
                'ridge_pred': rp_cls.tolist(),
                'zero_top5': topk_compact(z_seg, 5),
                'ridge_top5': topk_compact(r_seg, 5),
                'zero_acc': round(100.0 * float(np.mean(zp_cls == t_seg)), 2),
                'ridge_acc': round(100.0 * float(np.mean(rp_cls == t_seg)), 2),
                'rescued_indices': rescued,
                'waveforms': extract_continuous_waveforms(raw_windows, args.win_step, missing, imputer, a, b, max_channels=4),
            }
        segments_out.append({
            'id': seg_id,
            'name': seg_name,
            'window_start': int(a),
            'window_end': int(b),
            'step_seconds': round(16.0 / 30.0, 3),  # OPP is 30Hz, step=16
            'truth': t_seg.tolist(),
            'scenarios': scen_dict,
        })

    return {
        'name': 'OPP (Opportunity)',
        'n_channels': 79,
        'sampling_hz': 30,
        'win_size': 32,
        'win_step': 16,
        'classes_zh': OPP_CLASSES_ZH,
        'segments': segments_out,
    }, per_class_rows


@torch.inference_mode()
def export_pamap2(device, report_dir):
    print('Exporting PAMAP2 visualization data...', flush=True)
    args = Namespace(**PAMAP2_SETTINGS)
    data = HARDataLoader(args)
    model = select_model(data, args, device).to(device).eval()
    imputer = RidgeImputer.fit(data.train_x)
    corr_matrix = np.abs(np.corrcoef(data.train_x.astype(np.float64), rowvar=False))
    np.save(report_dir / 'pamap2_corr_matrix.npy', corr_matrix.astype(np.float32))

    loader = data.test_data()
    n_windows = len(loader) * args.batch_size
    raw_windows = loader.dataset.samples[:n_windows]
    inputs = torch.from_numpy(raw_windows).to(device)
    truth = loader.dataset.labels[:n_windows]

    disp_cases = dispersed_masks_pamap2(data.DB, widths=(5, 10))
    p_inter = pd.read_csv(FRAME_WISE / 'pamap2_experiments/robustness/cdrop-ridge-interaction/per_mask.csv')
    c10_best = p_inter[(p_inter['mask_family'] == 'contiguous') & (p_inter['masked_channels'] == 10)]
    c10_start = int(c10_best.groupby('missing_0based')['ridge_gain_on_pp'].mean().idxmax().split()[0])

    scenarios = [
        ('contiguous_10', '连续缺失 10 通道 (19.2%)', tuple(range(c10_start, c10_start + 10))),
        ('dispersed_10', '分散缺失 10 通道 (19.2%)', disp_cases[5]),
        ('hand_imu', '手腕 IMU 整体掉线 (17 通道, 32.7%)', PHYSICAL_IMU_MASKS[0][1]),
        ('chest_imu', '胸口 IMU 整体掉线 (17 通道, 32.7%)', PHYSICAL_IMU_MASKS[1][1]),
        ('ankle_imu', '脚踝 IMU 整体掉线 (17 通道, 32.7%)', PHYSICAL_IMU_MASKS[2][1]),
    ]

    scen_tensors = {}
    for key, label, missing in scenarios:
        masked, filled = prepare_inputs(inputs, missing, imputer.coefficients(missing))
        scen_tensors[key] = (masked.cpu(), filled.cpu())

    per_class_rows = []
    demo_probs = {}
    present_classes = sorted(set(truth.tolist()))
    for seed in (42, 43, 44):
        run, epochs = ranked_ensemble_pamap2(FRAME_WISE / 'pamap2_experiments', seed, 'fixed')
        active_keys = [k for k, _, _ in scenarios] if seed == 42 else ['ankle_imu', 'hand_imu', 'contiguous_10']
        totals = {'clean': torch.zeros((n_windows, data.n_classes), dtype=torch.float64, device=device)}
        for k in active_keys:
            totals[f'{k}_z'] = torch.zeros((n_windows, data.n_classes), dtype=torch.float64, device=device)
            totals[f'{k}_r'] = torch.zeros((n_windows, data.n_classes), dtype=torch.float64, device=device)

        for epoch in epochs:
            load_epoch_pamap2(model, run, epoch, seed)
            totals['clean'] += probabilities(model, [inputs])[0]
            for k in active_keys:
                m_cpu, f_cpu = scen_tensors[k]
                totals[f'{k}_z'] += probabilities(model, [m_cpu.to(device)])[0]
                totals[f'{k}_r'] += probabilities(model, [f_cpu.to(device)])[0]

        clean_p = (totals['clean'] / len(epochs)).cpu().numpy()
        clean_f1s = 100.0 * f1_score(truth, clean_p.argmax(1), labels=list(range(data.n_classes)), average=None, zero_division=0)
        for c in present_classes:
            per_class_rows.append(dict(dataset='PAMAP2', seed=seed, scenario='clean', class_id=c,
                                       class_name=PAMAP2_CLASSES_ZH[c], zero_f1=clean_f1s[c], ridge_f1=clean_f1s[c]))

        for key, label, missing in scenarios:
            if key not in active_keys:
                continue
            z_p = (totals[f'{key}_z'] / len(epochs)).cpu().numpy()
            r_p = (totals[f'{key}_r'] / len(epochs)).cpu().numpy()
            if seed == 42:
                demo_probs[key] = (z_p, r_p, missing, label)
            if key in ('ankle_imu', 'hand_imu', 'contiguous_10'):
                z_f1s = 100.0 * f1_score(truth, z_p.argmax(1), labels=list(range(data.n_classes)), average=None, zero_division=0)
                r_f1s = 100.0 * f1_score(truth, r_p.argmax(1), labels=list(range(data.n_classes)), average=None, zero_division=0)
                for c in present_classes:
                    per_class_rows.append(dict(dataset='PAMAP2', seed=seed, scenario=key, class_id=c,
                                               class_name=PAMAP2_CLASSES_ZH[c], zero_f1=z_f1s[c], ridge_f1=r_f1s[c]))
        if seed == 42:
            demo_probs['clean'] = clean_p

    # Two super clear PAMAP2 continuous multi-activity segments (~120 windows each, ~116 seconds)
    # Segment 1: Vacuum -> Ascend -> Descend -> Ascend -> Descend -> Walk (windows 1310..1630, stride 2 -> 160 windows or direct 1320..1620 stride 2 = 150)
    # Let's use contiguous windows without dropping transitions:
    # 1325..1505 (180 windows: Vacuum -> Ascend -> Descend -> Ascend) or 1445..1625 (Descend -> Ascend -> Descend -> Walk)
    # Better: 1320..1620 sampled every 2 windows (150 points) OR exact 120 windows 1320..1440 & 1465..1625 & 2110..2410!
    # Keep exact contiguous windows (step=1 window) so waveform stitching is 100% continuous!
    seg_specs = [
        ('pamap2_walk_stairs', '下肢步态切换：下楼梯 → 平地行走 → 健步走', 1520, 1920, 3),
        ('pamap2_stand_iron', '静态姿态与家务：静坐 → 站立 → 熨烫', 400, 800, 3),
        ('pamap2_stairs_walk', '室内多活动切换：吸尘 → 上下楼梯 → 行走', 1315, 1635, 2),
        ('pamap2_outdoor_sport', '有氧运动递增：行走 → 健步走 → 骑行 → 跑步', 1835, 2435, 4),
        ('pamap2_lie_sit_stand', '卧姿到起立过渡：平躺 → 静坐 → 站立', 120, 540, 3),
        ('pamap2_housework', '长时家务作业：站立 → 熨烫 → 吸尘', 650, 1250, 4),
    ]
    segments_out = []
    for seg_id, seg_name, a, b, win_stride in seg_specs:
        idx = np.arange(a, b, win_stride)
        t_seg = truth[idx]
        clean_seg = demo_probs['clean'][idx]
        scen_dict = {
            'clean': {
                'label': '无传感器缺失（完整 52 通道）',
                'missing_channels': [],
                'zero_pred': clean_seg.argmax(1).tolist(),
                'ridge_pred': clean_seg.argmax(1).tolist(),
                'zero_top5': topk_compact(clean_seg, 5),
                'ridge_top5': topk_compact(clean_seg, 5),
                'zero_acc': round(100.0 * float(np.mean(clean_seg.argmax(1) == t_seg)), 2),
                'ridge_acc': round(100.0 * float(np.mean(clean_seg.argmax(1) == t_seg)), 2),
                'rescued_indices': [],
                'waveforms': None,
            }
        }
        for key, label, missing in scenarios:
            z_p, r_p, _, _ = demo_probs[key]
            z_seg, r_seg = z_p[idx], r_p[idx]
            zp_cls, rp_cls = z_seg.argmax(1), r_seg.argmax(1)
            rescued = np.where((zp_cls != t_seg) & (rp_cls == t_seg))[0].tolist()
            scen_dict[key] = {
                'label': label,
                'missing_channels': list(missing),
                'zero_pred': zp_cls.tolist(),
                'ridge_pred': rp_cls.tolist(),
                'zero_top5': topk_compact(z_seg, 5),
                'ridge_top5': topk_compact(r_seg, 5),
                'zero_acc': round(100.0 * float(np.mean(zp_cls == t_seg)), 2),
                'ridge_acc': round(100.0 * float(np.mean(rp_cls == t_seg)), 2),
                'rescued_indices': rescued,
                'waveforms': extract_continuous_waveforms(raw_windows, args.win_step, missing, imputer, a, b, max_channels=4),
            }
        segments_out.append({
            'id': seg_id,
            'name': seg_name,
            'window_start': int(a),
            'window_end': int(b),
            'window_stride': int(win_stride),
            'step_seconds': round(32.0 / 33.33 * win_stride, 3),  # 33.3Hz, step=32
            'truth': t_seg.tolist(),
            'scenarios': scen_dict,
        })

    return {
        'name': 'PAMAP2 (Physical Activity)',
        'n_channels': 52,
        'sampling_hz': 33,
        'win_size': 168,
        'win_step': 32,
        'classes_zh': PAMAP2_CLASSES_ZH,
        'segments': segments_out,
    }, per_class_rows


def main():
    os.chdir(FRAME_WISE)
    report_dir = FRAME_WISE / 'report'
    data_dir = report_dir / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True

    opp_demo, opp_cls = export_opp(device, data_dir)
    pamap2_demo, pamap2_cls = export_pamap2(device, data_dir)

    per_class = pd.DataFrame(opp_cls + pamap2_cls)
    per_class.to_csv(data_dir / 'per_class_f1.csv', index=False, float_format='%.4f')

    # Also embed high-level summary stats for the interactive dashboard
    opp_sum = pd.read_csv(FRAME_WISE / 'cdrop_experiments/robustness/cdrop-ridge-interaction/summary.csv')
    opp_clean = pd.read_csv(FRAME_WISE / 'cdrop_experiments/robustness/cdrop-ridge-interaction/clean_reference.csv')
    pamap2_sum = pd.read_csv(FRAME_WISE / 'pamap2_experiments/robustness/cdrop-ridge-interaction/summary.csv')
    pamap2_imu = pd.read_csv(FRAME_WISE / 'pamap2_experiments/robustness/cdrop-ridge-interaction/physical_imu_summary.csv')
    pamap2_clean = pd.read_csv(FRAME_WISE / 'pamap2_experiments/robustness/cdrop-ridge-interaction/clean_reference.csv')

    payload = {
        'datasets': {
            'opp': opp_demo,
            'pamap2': pamap2_demo,
        },
        'benchmarks': {
            'opp_clean_fixed': round(float(opp_clean['on_clean_f1_pct'].mean()), 2),
            'opp_clean_nocdrop': round(float(opp_clean['off_clean_f1_pct'].mean()), 2),
            'pamap2_clean_fixed': round(float(pamap2_clean['on_clean_f1_pct'].mean()), 2),
            'pamap2_clean_nocdrop': round(float(pamap2_clean['off_clean_f1_pct'].mean()), 2),
            'opp_summary': opp_sum.round(3).to_dict(orient='records'),
            'pamap2_summary': pamap2_sum.round(3).to_dict(orient='records'),
            'pamap2_imu': pamap2_imu.round(3).to_dict(orient='records'),
        },
    }
    out_json = data_dir / 'demo_payload.json'
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, default=lambda o: int(o) if isinstance(o, np.integer) else float(o)),
        encoding='utf-8',
    )
    print(f'Exported visualization data to {data_dir} ({out_json.stat().st_size / 1024:.1f} KB)', flush=True)


if __name__ == '__main__':
    main()
