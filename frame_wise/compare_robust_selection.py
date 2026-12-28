from argparse import Namespace
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from data.data_loader import HARDataLoader
from ensemble import model_ranking
from evaluate_cdrop_robustness import EXPERIMENT, FRAME_WISE, SETTINGS, mask_cases
from models.model import select_model


def prepare_cases(loader, cases, device):
    n_windows = len(loader) * SETTINGS['batch_size']
    inputs = torch.from_numpy(loader.dataset.samples[:n_windows]).to(device)
    masked = []
    for width, start in cases:
        case_inputs = inputs.clone() if width else inputs
        case_inputs[:, :, start:start + width] = 0
        masked.append(case_inputs)
    return masked, loader.dataset.labels[:n_windows]


def probabilities(model, inputs):
    return torch.stack([
        torch.cat([model(batch).softmax(dim=1) for batch in case.split(SETTINGS['batch_size'])])
        for case in inputs
    ])


def macro_scores(scores, truth):
    return np.array([
        100 * f1_score(truth, prediction, average='macro')
        for prediction in scores.argmax(dim=-1).cpu().numpy()
    ])


def load_epoch(model, run, epoch, seed, *, drop_channel=True):
    path = run / 'saved_models' / f'{EXPERIMENT}_{epoch}'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(SETTINGS, seed=seed, c_drop_schedule='fixed', validation_eval=True,
                    dynamic_data=True, mixup=True, drop_channel=drop_channel)
    if checkpoint['epoch'] != epoch + 1 or any(
        checkpoint['training_settings'].get(key) != value for key, value in expected.items()
    ):
        raise ValueError(f'Unexpected checkpoint configuration: {path}')
    model.load_state_dict(checkpoint['model_state_dict'])


@torch.inference_mode()
def compare_seed(source, seed, model, valid, test, cases):
    job = source / f'seed-{seed}' / 'fixed'
    candidates = sorted(job.glob(f'root_result_*/trials/{EXPERIMENT}.npy'))
    if not candidates or not (job / '.complete').is_file():
        raise ValueError(f'No completed original ConvBoost run: {job}')
    run = candidates[-1].parents[1]
    history = np.load(run / 'results' / (EXPERIMENT + '.npy'))
    if not np.array_equal(history[:, 0], np.arange(100)):
        raise ValueError(f'Expected 100 epochs in {run}')
    widths = np.array([width for width, _ in cases])
    validation = []
    for epoch in range(len(history)):
        load_epoch(model, run, epoch, seed)
        scores = macro_scores(probabilities(model, valid[0]), valid[1])
        validation.append([scores[widths == width].mean() for width in (0, 8, 16)])
    validation = np.asarray(validation)
    if np.max(np.abs(validation[:, 0] - 100 * history[:, 2])) > 0.2:
        raise ValueError(f'Recomputed clean validation scores do not reproduce {run}')
    robust_scores = validation @ np.array([0.5, 0.25, 0.25])
    selections = {
        'clean-rank': model_ranking(history, shown_TopN=20),
        'mixed-rank': np.argsort(-robust_scores, kind='stable')[:20],
    }
    print(f'Seed {seed}: {len(set(selections["clean-rank"]) & set(selections["mixed-rank"]))}/20 shared checkpoints',
          flush=True)
    sums = {
        policy: torch.zeros((len(cases), len(test[1]), 18), dtype=torch.float64, device=test[0][0].device)
        for policy in selections
    }
    for epoch in sorted(set().union(*selections.values())):
        load_epoch(model, run, epoch, seed)
        scores = probabilities(model, test[0])
        for policy, epochs in selections.items():
            if epoch in epochs:
                sums[policy] += scores

    rows = []
    scores_by_policy = {policy: macro_scores(ensemble, test[1]) for policy, ensemble in sums.items()}
    saved, saved_targets = np.load(candidates[-1])
    if not np.all(saved_targets.argmax(axis=-1) == test[1]):
        raise ValueError(f'Test labels do not reproduce {run}')
    saved_score = 100 * f1_score(test[1], saved.mean(axis=0).argmax(axis=1), average='macro')
    if abs(scores_by_policy['clean-rank'][0] - saved_score) > 0.1:
        raise ValueError(f'Clean test baseline does not reproduce {run}')
    for policy, scores in scores_by_policy.items():
        for (width, start), score in zip(cases, scores):
            rows.append(dict(seed=seed, policy=policy, width=width, start=start, macro_f1_pct=score))
    return rows


def main():
    os.chdir(FRAME_WISE)
    source = FRAME_WISE / 'cdrop_experiments'
    args = Namespace(**SETTINGS)
    dataset = HARDataLoader(args)
    cases = mask_cases(dataset.DB, 5)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    model = select_model(dataset, args, device).to(device).eval()
    valid = prepare_cases(dataset.valid_data(), cases, device)
    test = prepare_cases(dataset.test_data(), cases, device)
    print(f'{len(valid[1])} validation windows, {len(test[1])} test windows, {len(cases)} mask cases on {device}.',
          flush=True)

    rows = []
    for seed in (42, 43, 44):
        print(f'Scoring 100 checkpoints for seed {seed} on validation.', flush=True)
        rows.extend(compare_seed(source, seed, model, valid, test, cases))
    details = pd.DataFrame(rows)
    per_seed = details.groupby(['seed', 'policy', 'width'], as_index=False).agg(
        macro_f1_pct=('macro_f1_pct', 'mean'), worst_f1_pct=('macro_f1_pct', 'min'),
    )
    output = source / 'robustness' / 'checkpoint-selection'
    output.mkdir(parents=True, exist_ok=True)
    details.to_csv(output / 'per_mask.csv', index=False, float_format='%.6f')
    per_seed.to_csv(output / 'per_seed.csv', index=False, float_format='%.6f')
    print(per_seed.round(3).to_string(index=False))
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
