from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

from main import lock_run


FRAME_WISE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
DEFAULT_MODES = ('no-cdrop', 'fixed')
EXPERIMENT = 'CNN-3L_Framewise_52'


def run_experiment(job_directory, seed, mode):
    completed = job_directory / '.complete'
    if completed.is_file():
        print(f'Already complete: seed={seed}, mode={mode}', flush=True)
        return

    command = [
        sys.executable, '-u', str(FRAME_WISE / 'main.py'),
        '--dataset=2', '--model_name=CNN-3L', '--cnn_channel=256',
        '--win_size=168', '--win_step=32', '--test_win=168', '--batch_size=256',
        '--epochs=100', '--best_models=20',
        '--validation-eval', f'--seed={seed}',
    ]
    if mode == 'no-cdrop':
        command.extend(('--dynamic_data=True', '--mixup=True'))
    else:
        command.extend(('--epoch_wise=True', '--c-drop-schedule=fixed'))

    runs = sorted(path for path in job_directory.glob('root_result_*') if path.is_dir())
    latest_run = next((
        run for run in reversed(runs)
        if any(path.is_file() and path.name.rsplit('_', 1)[-1].isdigit()
               for path in (run / 'saved_models').glob(f'{EXPERIMENT}_*'))
    ), None)
    if latest_run is None:
        command.extend(('--output-root', str(job_directory)))
        print(f'Starting PAMAP2: seed={seed}, mode={mode}', flush=True)
    else:
        command.extend(('--resume', str(latest_run)))
        print(f'Resuming PAMAP2: seed={seed}, mode={mode}, run={latest_run}', flush=True)

    subprocess.run(command, cwd=FRAME_WISE, check=True)
    completed.touch()


def main():
    parser = ArgumentParser(description='Run paired PAMAP2 + CNN-3L C-Drop experiments.')
    parser.add_argument('--output-root', type=Path, default=FRAME_WISE / 'pamap2_experiments',
                        help='directory for the PAMAP2 experiments')
    parser.add_argument('--modes', nargs='+', choices=('no-cdrop', 'fixed'), default=DEFAULT_MODES)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    print(f'PAMAP2 experiment directory: {output_root}', flush=True)

    with lock_run(output_root):
        for seed in args.seeds:
            for mode in args.modes:
                run_experiment(output_root / f'seed-{seed}' / mode, seed, mode)
    print('All PAMAP2 experiments completed.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Run the same command to continue.')
    except subprocess.CalledProcessError as error:
        sys.exit(f'Training exited with status {error.returncode}.')
