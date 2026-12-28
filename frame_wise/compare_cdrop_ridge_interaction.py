from argparse import Namespace
import os

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import f1_score
import torch

from compare_ridge_imputation import ranked_ensemble
from compare_robust_selection import load_epoch, macro_scores, probabilities
from compare_unseen_ridge_masks import dispersed_masks, prepare_inputs
from data.data_loader import HARDataLoader
from evaluate_cdrop_robustness import EXPERIMENT, FRAME_WISE, SETTINGS, mask_cases
from models.model import select_model
from ridge_imputer import RidgeImputer
from run_cdrop_experiments import SEEDS


MODES = ('no-cdrop', 'fixed')
CELLS = ['off_zero_f1_pct', 'off_ridge_f1_pct', 'on_zero_f1_pct', 'on_ridge_f1_pct']


def mask_plan(n_channels):
    contiguous = [tuple(range(start, start + width)) for width, start in mask_cases(n_channels, 5)[1:]]
    return [('contiguous', mask) for mask in contiguous] + [
        ('dispersed', mask) for mask in dispersed_masks(n_channels)
    ]


def paired_effects(frame):
    frame = frame.copy()
    frame['ridge_gain_off_pp'] = frame['off_ridge_f1_pct'] - frame['off_zero_f1_pct']
    frame['ridge_gain_on_pp'] = frame['on_ridge_f1_pct'] - frame['on_zero_f1_pct']
    frame['c_drop_gain_zero_pp'] = frame['on_zero_f1_pct'] - frame['off_zero_f1_pct']
    frame['c_drop_gain_ridge_pp'] = frame['on_ridge_f1_pct'] - frame['off_ridge_f1_pct']
    frame['interaction_pp'] = frame['ridge_gain_on_pp'] - frame['ridge_gain_off_pp']
    return frame


def clean_reference(run, truth, n_classes):
    probs, labels = np.load(run / 'trials' / (EXPERIMENT + '.npy'))
    if probs.shape != (20, len(truth), n_classes) or not np.all(labels.argmax(axis=-1) == truth):
        raise ValueError(f'Saved predictions do not match the current OPP test split: {run}')
    return 100 * f1_score(truth, probs.mean(axis=0).argmax(axis=1), average='macro')


def score_ensemble(model, run, epochs, seed, mode, candidates, truth, n_classes, check_clean):
    totals = torch.zeros((len(candidates), len(truth), n_classes),
                         dtype=torch.float64, device=candidates[0].device)
    for epoch in epochs:
        load_epoch(model, run, epoch, seed, drop_channel=mode == 'fixed')
        totals += probabilities(model, candidates)
    scores = macro_scores(totals, truth)
    if check_clean and abs(scores[-1] - clean_reference(run, truth, n_classes)) > 0.1:
        raise ValueError(f'Clean Macro-F1 does not reproduce the saved ensemble: {run}')
    return scores


@torch.inference_mode()
def main():
    os.chdir(FRAME_WISE)
    source = FRAME_WISE / 'cdrop_experiments'
    ensembles = {(seed, mode): ranked_ensemble(source, seed, mode) for seed in SEEDS for mode in MODES}
    args = Namespace(**SETTINGS)
    data = HARDataLoader(args)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    model = select_model(data, args, device).to(device).eval()
    imputer = RidgeImputer.fit(data.train_x)
    loader = data.test_data()
    n_windows = len(loader) * args.batch_size
    inputs = torch.from_numpy(loader.dataset.samples[:n_windows]).to(device)
    truth = loader.dataset.labels[:n_windows]
    cases = mask_plan(data.DB)
    rows = []
    clean_scores = {}
    # Two mask cases at a time keeps the input tensors small enough for the laptop GPU.
    for start in range(0, len(cases), 2):
        group = cases[start:start + 2]
        candidates = [
            tensor for _, missing in group
            for tensor in prepare_inputs(inputs, missing, imputer.coefficients(missing))
        ]
        if start == 0:
            candidates.append(inputs)
        print(f'Evaluating mask cases {start + 1}-{start + len(group)} of {len(cases)} on {device}.', flush=True)
        for seed in SEEDS:
            scores = []
            for mode in MODES:
                run, epochs = ensembles[seed, mode]
                result = score_ensemble(model, run, epochs, seed, mode, candidates, truth,
                                        data.n_classes, check_clean=start == 0)
                if start == 0:
                    clean_scores[seed, mode] = result[-1]
                scores.append(result[:2 * len(group)].reshape(len(group), 2))
            for i, (family, missing) in enumerate(group):
                rows.append(dict(
                    seed=seed, mask_family=family, mask_id=start + i + 1, masked_channels=len(missing),
                    missing_0based=' '.join(map(str, missing)),
                    **dict(zip(CELLS, (*scores[0][i], *scores[1][i]))),
                ))
        del candidates

    details = paired_effects(pd.DataFrame(rows))
    keys = ['seed', 'mask_family', 'masked_channels']
    groups = details.groupby(keys)
    per_seed = groups.mean(numeric_only=True).drop(columns='mask_id')
    per_seed = per_seed.join(groups[CELLS].min().add_prefix('worst_')).reset_index()
    across_seeds = per_seed.groupby(['mask_family', 'masked_channels'])
    summary = across_seeds.mean(numeric_only=True).drop(columns='seed')
    count = across_seeds['interaction_pp'].size()
    radius = across_seeds['interaction_pp'].std() / np.sqrt(count) * t.ppf(.975, count - 1)
    summary['paired_seeds'] = count
    summary['interaction_ci95_low_pp'] = summary['interaction_pp'] - radius
    summary['interaction_ci95_high_pp'] = summary['interaction_pp'] + radius
    clean = pd.DataFrame([
        dict(seed=seed, off_clean_f1_pct=clean_scores[seed, 'no-cdrop'],
             on_clean_f1_pct=clean_scores[seed, 'fixed'])
        for seed in SEEDS
    ])

    output = source / 'robustness' / 'cdrop-ridge-interaction'
    output.mkdir(parents=True, exist_ok=True)
    details.to_csv(output / 'per_mask.csv', index=False, float_format='%.6f')
    per_seed.to_csv(output / 'per_seed.csv', index=False, float_format='%.6f')
    summary.to_csv(output / 'summary.csv', float_format='%.6f')
    clean.to_csv(output / 'clean_reference.csv', index=False, float_format='%.6f')
    print(summary[CELLS + ['ridge_gain_off_pp', 'ridge_gain_on_pp', 'interaction_pp',
                          'interaction_ci95_low_pp', 'interaction_ci95_high_pp']].round(3).to_string())
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
