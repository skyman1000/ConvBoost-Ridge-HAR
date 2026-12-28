from argparse import Namespace
import os

import numpy as np
import pandas as pd
import torch

from compare_ridge_imputation import fixed_ensemble
from compare_robust_selection import load_epoch, macro_scores, probabilities
from data.data_loader import HARDataLoader
from evaluate_cdrop_robustness import FRAME_WISE, SETTINGS
from models.model import select_model
from ridge_imputer import RidgeImputer


def dispersed_masks(n_channels):
    rng = np.random.default_rng(2026)
    cases = []
    for width in (8, 16):
        masks = set()
        while len(masks) < 5:
            missing = tuple(sorted(rng.choice(n_channels, size=width, replace=False)))
            if missing[-1] - missing[0] + 1 > width:
                masks.add(missing)
        cases.extend(sorted(masks))
    return cases


def prepare_inputs(inputs, missing, coefficients):
    observed, weights, bias = coefficients
    weights = torch.as_tensor(weights, dtype=inputs.dtype, device=inputs.device)
    bias = torch.as_tensor(bias, dtype=inputs.dtype, device=inputs.device)
    masked = inputs.clone()
    masked[:, :, missing] = 0
    filled = masked.clone()
    filled[:, :, missing] = masked[:, :, observed] @ weights + bias
    return masked, filled


@torch.inference_mode()
def main():
    os.chdir(FRAME_WISE)
    source = FRAME_WISE / 'cdrop_experiments'
    output = source / 'robustness' / 'dispersed-ridge-imputation'
    output.mkdir(parents=True, exist_ok=True)
    data = HARDataLoader(Namespace(**SETTINGS))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    model = select_model(data, Namespace(**SETTINGS), device).to(device).eval()
    cases = dispersed_masks(data.DB)
    stats = output / 'ridge_training_statistics.npz'
    RidgeImputer.fit(data.train_x).save(stats)
    imputer = RidgeImputer.load(stats)

    test = data.test_data()
    n_windows = len(test) * SETTINGS['batch_size']
    inputs = torch.from_numpy(test.dataset.samples[:n_windows]).to(device)
    truth = test.dataset.labels[:n_windows]
    ensembles = {seed: fixed_ensemble(source, seed) for seed in (42, 43, 44)}
    rows = []
    for case, missing in enumerate(cases, start=1):
        print(f'Mask {case}/{len(cases)}: {len(missing)} dispersed channels', flush=True)
        candidates = prepare_inputs(inputs, missing, imputer.coefficients(missing))
        for seed, (run, epochs) in ensembles.items():
            total = torch.zeros((len(candidates), n_windows, data.n_classes),
                                dtype=torch.float64, device=device)
            for epoch in epochs:
                load_epoch(model, run, epoch, seed)
                total += probabilities(model, candidates)
            baseline, score = macro_scores(total, truth)
            rows.append(dict(
                seed=seed, mask_id=case, masked_channels=len(missing), missing_0based=' '.join(map(str, missing)),
                zero_f1_pct=baseline, ridge_f1_pct=score, delta_pp=score - baseline,
            ))
    details = pd.DataFrame(rows)
    metrics = ['zero_f1_pct', 'ridge_f1_pct', 'delta_pp']
    groups = details.groupby(['seed', 'masked_channels'])
    per_seed = groups[metrics].mean().join(
        groups[['zero_f1_pct', 'ridge_f1_pct']].min().add_prefix('worst_'),
    ).reset_index()
    summary = per_seed.groupby('masked_channels').mean(numeric_only=True).drop(columns='seed')
    details.to_csv(output / 'per_mask.csv', index=False, float_format='%.6f')
    per_seed.to_csv(output / 'per_seed.csv', index=False, float_format='%.6f')
    summary.to_csv(output / 'summary.csv', float_format='%.6f')
    print(summary.round(3).to_string())
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
