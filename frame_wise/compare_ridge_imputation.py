from argparse import Namespace
import os

import numpy as np
import pandas as pd
import torch

from compare_robust_selection import load_epoch, macro_scores, prepare_cases, probabilities
from data.data_loader import HARDataLoader
from ensemble import model_ranking
from evaluate_cdrop_robustness import EXPERIMENT, FRAME_WISE, SETTINGS, mask_cases
from models.model import select_model
from ridge_imputer import RIDGE_PENALTY, RidgeImputer


def fit_ridge_imputers(train_x, cases):
    imputer = RidgeImputer.fit(train_x)
    return [imputer.coefficients(range(start, start + width)) for width, start in cases]


def impute_cases(zeroed, cases, imputers):
    imputed = []
    for (width, start), inputs, (observed, weights, bias) in zip(cases, zeroed, imputers):
        reconstructed = inputs.clone()
        reconstructed[:, :, start:start + width] = (
            inputs[:, :, observed] @ torch.as_tensor(weights, dtype=inputs.dtype, device=inputs.device)
            + torch.as_tensor(bias, dtype=inputs.dtype, device=inputs.device)
        )
        imputed.append(reconstructed)
    return imputed


def ranked_ensemble(source, seed, mode):
    job = source / f'seed-{seed}' / mode
    trials = sorted(job.glob(f'root_result_*/trials/{EXPERIMENT}.npy'))
    if not trials or not (job / '.complete').is_file():
        raise ValueError(f'No complete run: {job}')
    run = trials[-1].parents[1]
    history = np.load(run / 'results' / (EXPERIMENT + '.npy'))
    if not np.array_equal(history[:, 0], np.arange(100)):
        raise ValueError(f'Expected 100 epochs in {run}')
    return run, model_ranking(history, shown_TopN=20)


def fixed_ensemble(source, seed):
    return ranked_ensemble(source, seed, 'fixed')


@torch.inference_mode()
def main():
    os.chdir(FRAME_WISE)
    source = FRAME_WISE / 'cdrop_experiments'
    args = Namespace(**SETTINGS)
    data = HARDataLoader(args)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    model = select_model(data, args, device).to(device).eval()
    cases = mask_cases(data.DB, 5)[1:]
    zeroed, truth = prepare_cases(data.test_data(), cases, device)
    imputed = impute_cases(zeroed, cases, fit_ridge_imputers(data.train_x, cases))

    previous = pd.read_csv(source / 'robustness' / 'persistent-vs-fixed' / 'per_mask.csv')
    baseline = previous[(previous['mode'] == 'fixed') & (previous['masked_channels'] > 0)]
    rows = []
    for seed in (42, 43, 44):
        print(f'Evaluating training-only ridge imputation, seed={seed} on {device}.', flush=True)
        run, epochs = fixed_ensemble(source, seed)
        total = torch.zeros((len(cases), len(truth), data.n_classes), dtype=torch.float64, device=device)
        for epoch in epochs:
            load_epoch(model, run, epoch, seed)
            total += probabilities(model, imputed)
        for (width, start), score in zip(cases, macro_scores(total, truth)):
            rows.append(dict(seed=seed, masked_channels=width, start_channel_0based=start,
                             imputed_macro_f1_pct=score))

    keys = ['seed', 'masked_channels', 'start_channel_0based']
    details = pd.DataFrame(rows).merge(baseline[keys + ['macro_f1_pct']], on=keys, validate='one_to_one')
    if len(details) != len(rows):
        raise ValueError('Zero-fill scores do not cover the same mask cases')
    details = details.rename(columns={'macro_f1_pct': 'zero_macro_f1_pct'})
    details['delta_pp'] = details['imputed_macro_f1_pct'] - details['zero_macro_f1_pct']
    per_seed = details.groupby(['seed', 'masked_channels'], as_index=False).agg(
        zero_macro_f1_pct=('zero_macro_f1_pct', 'mean'),
        imputed_macro_f1_pct=('imputed_macro_f1_pct', 'mean'), delta_pp=('delta_pp', 'mean'),
        worst_zero_f1_pct=('zero_macro_f1_pct', 'min'), worst_imputed_f1_pct=('imputed_macro_f1_pct', 'min'),
    )
    output = source / 'robustness' / 'ridge-imputation'
    output.mkdir(parents=True, exist_ok=True)
    details.to_csv(output / 'per_mask.csv', index=False, float_format='%.6f')
    per_seed.to_csv(output / 'per_seed.csv', index=False, float_format='%.6f')
    print(per_seed.round(3).to_string(index=False))
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
