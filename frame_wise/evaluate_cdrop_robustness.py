from argparse import ArgumentParser, Namespace
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from cfg_data import C_DROP_SCHEDULES, STANDARD_C_DROP_SCHEDULES
from data.data_loader import HARDataLoader
from ensemble import model_ranking
from models.model import select_model


FRAME_WISE = Path(__file__).resolve().parent
EXPERIMENT = 'CNN-3L_Framewise_79'
SETTINGS = dict(dataset=1, model_name='CNN-3L', cnn_channel=256, win_size=32, win_step=16, batch_size=256)


def mask_cases(n_channels, positions, widths=(8, 16)):
    cases = [(0, 0)]
    for width in widths:
        starts = np.linspace(0, n_channels - width, positions) if positions > 1 else [(n_channels - width) / 2]
        cases.extend((width, start) for start in np.rint(starts).astype(int).tolist())
    return cases


@torch.inference_mode()
def evaluate_run(run, seed, mode, model, inputs, truth, cases, device):
    trial = np.load(run / 'trials' / (EXPERIMENT + '.npy'))
    clean_probs, saved_targets = trial
    if clean_probs.shape != (20, len(truth), 18) or not np.all(saved_targets.argmax(axis=-1) == truth):
        raise ValueError(f'Saved predictions do not match the current OPP test split: {run}')
    history = np.load(run / 'results' / (EXPERIMENT + '.npy'))
    if not np.array_equal(history[:, 0], np.arange(100)):
        raise ValueError(f'Expected a complete 100-epoch run: {run}')
    ranked_epochs = model_ranking(history, shown_TopN=20)
    scores = torch.zeros((len(cases), len(truth), 18), dtype=torch.float64, device=device)
    batch_size = SETTINGS['batch_size']
    for epoch in ranked_epochs:
        path = run / 'saved_models' / f'{EXPERIMENT}_{epoch}'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        settings = checkpoint['training_settings']
        expected = dict(SETTINGS, seed=seed, c_drop_schedule=mode, validation_eval=True,
                        dynamic_data=True, drop_channel=True, mixup=True)
        if any(settings.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Checkpoint settings do not match this paired experiment: {path}')
        model.load_state_dict(checkpoint['model_state_dict'])
        for case_index, (width, start) in enumerate(cases):
            for offset in range(0, len(truth), batch_size):
                batch = inputs[offset:offset + batch_size]
                if width:
                    batch = batch.clone()
                    batch[:, :, start:start + width] = 0
                scores[case_index, offset:offset + len(batch)] += model(batch).softmax(dim=1)

    saved_clean_f1 = f1_score(truth, clean_probs.mean(axis=0).argmax(axis=1), average='macro')
    predictions = scores.argmax(dim=-1).cpu().numpy()
    clean_f1 = f1_score(truth, predictions[0], average='macro')
    if abs(clean_f1 - saved_clean_f1) > 0.001:
        raise ValueError(f'Clean reevaluation differs from saved Macro-F1 by over 0.1 points: {run}')
    result = []
    for (width, start), prediction in zip(cases, predictions):
        macro_f1 = f1_score(truth, prediction, average='macro')
        result.append(dict(
            seed=seed, mode=mode, masked_channels=width, start_channel_0based=start if width else None,
            macro_f1_pct=100 * macro_f1, drop_vs_clean_pp=100 * (clean_f1 - macro_f1),
        ))
    return result


def main():
    parser = ArgumentParser(description='Evaluate existing OPP + CNN ensembles under persistent channel masking.')
    parser.add_argument('--output-root', type=Path, default=FRAME_WISE / 'cdrop_experiments',
                        help='experiment directory created by run_cdrop_experiments.py')
    parser.add_argument('--modes', nargs='+', choices=C_DROP_SCHEDULES, default=STANDARD_C_DROP_SCHEDULES)
    parser.add_argument('--seeds', nargs='+', type=int, choices=(42, 43, 44), default=(42, 43, 44))
    parser.add_argument('--mask-positions', type=int, choices=range(1, 10), default=5)
    parser.add_argument('--mask-widths', nargs='+', type=int, choices=range(1, 79), default=(8, 16),
                        metavar='CHANNELS', help='masked block widths to test (default: 8 16)')
    parser.add_argument('--report-dir', type=Path, help='directory for the CSV reports')
    options = parser.parse_args()
    root = options.output_root.resolve()
    output = (options.report_dir.resolve() if options.report_dir else
              root / 'robustness' / f'positions-{options.mask_positions}')
    jobs = []
    for seed in dict.fromkeys(options.seeds):
        for mode in dict.fromkeys(options.modes):
            job = root / f'seed-{seed}' / mode
            trials = sorted(job.glob(f'root_result_*/trials/{EXPERIMENT}.npy'))
            if not (job / '.complete').is_file() or not trials:
                parser.error(f'No completed run: {job}')
            jobs.append((trials[-1].parents[1], seed, mode))

    os.chdir(FRAME_WISE)
    args = Namespace(**SETTINGS)
    data = HARDataLoader(args)
    test = data.test_data()
    n_windows = len(test) * args.batch_size
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    inputs = torch.from_numpy(test.dataset.samples[:n_windows]).to(device)
    truth = test.dataset.labels[:n_windows]
    model = select_model(data, args, device).to(device).eval()
    cases = mask_cases(data.DB, options.mask_positions, tuple(dict.fromkeys(options.mask_widths)))
    print(f'Evaluating {len(jobs)} ensembles on {device}, {n_windows} test windows, {len(cases)} mask cases.', flush=True)
    rows = []
    for run, seed, mode in jobs:
        print(f'Evaluating seed={seed}, mode={mode}', flush=True)
        rows.extend(evaluate_run(run, seed, mode, model, inputs, truth, cases, device))

    details = pd.DataFrame(rows)
    details['start_channel_0based'] = details['start_channel_0based'].astype('Int64')
    per_seed = details.groupby(['seed', 'mode', 'masked_channels'], as_index=False).agg(
        macro_f1_pct=('macro_f1_pct', 'mean'), worst_macro_f1_pct=('macro_f1_pct', 'min'),
        drop_vs_clean_pp=('drop_vs_clean_pp', 'mean'),
    )
    fixed = per_seed[per_seed['mode'] == 'fixed'][['seed', 'masked_channels', 'macro_f1_pct']]
    per_seed = per_seed.merge(fixed.rename(columns={'macro_f1_pct': 'fixed_macro_f1_pct'}),
                              on=['seed', 'masked_channels'], how='left')
    per_seed['delta_vs_fixed_pp'] = per_seed['macro_f1_pct'] - per_seed['fixed_macro_f1_pct']
    summary = per_seed.groupby(['mode', 'masked_channels'], as_index=False).agg(
        seeds=('seed', 'size'), mean_macro_f1_pct=('macro_f1_pct', 'mean'),
        sd_macro_f1_pct=('macro_f1_pct', 'std'), mean_drop_vs_clean_pp=('drop_vs_clean_pp', 'mean'),
        mean_worst_position_macro_f1_pct=('worst_macro_f1_pct', 'mean'),
        mean_delta_vs_fixed_pp=('delta_vs_fixed_pp', 'mean'),
    )
    output.mkdir(parents=True, exist_ok=True)
    details.to_csv(output / 'per_mask.csv', index=False, float_format='%.6f')
    per_seed.to_csv(output / 'per_seed.csv', index=False, float_format='%.6f')
    summary.to_csv(output / 'summary.csv', index=False, float_format='%.6f')
    print(summary.round(3).to_string(index=False))
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
