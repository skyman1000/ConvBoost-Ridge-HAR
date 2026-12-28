from argparse import ArgumentParser
from pathlib import Path


TIMED_C_DROP_SCHEDULES = ('linear', 'ramp-hold', 'reverse-ramp')
STANDARD_C_DROP_SCHEDULES = ('fixed', 'matched', *TIMED_C_DROP_SCHEDULES)
DISTILLATION_MODES = ('postmix-kd-clean', 'postmix-kd-ridge')
POSTMIX_MODES = ('postmix', 'postmix-mixed', 'postmix-low', *DISTILLATION_MODES)
C_DROP_SCHEDULES = (*STANDARD_C_DROP_SCHEDULES, 'persistent', *POSTMIX_MODES)


def get_args():
    parser = ArgumentParser(description='Ensemble')
    # dataset
    parser.add_argument('--dataset', type=int, default=1)  # 1 is opp79, 2 is pamap2, 3 is gotov

    # model parameter
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=int, default=0.5)
    parser.add_argument('--cnn_channel', type=int, default=256)
    parser.add_argument('--model_name', type=str, default='CNN-3L', help='CNN-3L, DCL-3L, RCNN')

    # ensemble settings
    parser.add_argument('--best_models', type=int, default=20)
    parser.add_argument('--noob_models', type=int, default=0)

    # epoch-wise settings
    parser.add_argument('--epoch_wise', type=bool, default=False)
    parser.add_argument('--dynamic_data', type=bool, default=False)
    parser.add_argument('--drop_channel', type=bool, default=False)
    parser.add_argument('--mixup', type=bool, default=False)
    parser.add_argument('--c-drop-schedule', choices=C_DROP_SCHEDULES, default='fixed',
                        help='C-Drop strategy; postmix-mixed keeps half unmasked and postmix-low halves the cap')

    # training settings
    parser.add_argument('--epochs', type=int, default=100)
    run_location = parser.add_mutually_exclusive_group()
    run_location.add_argument('--resume', type=Path, help='resume from the latest checkpoint in this run directory')
    run_location.add_argument('--output-root', type=Path, help='parent directory for a new run')
    parser.add_argument('--seed', type=int, help='random seed for paired experiments')
    parser.add_argument('--validation-eval', action='store_true',
                        help='disable model dropout when scoring validation checkpoints')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--win_size', type=int, default=32)
    parser.add_argument('--win_step', type=int, default=16)
    parser.add_argument('--test_win', type=int, default=32)
    # parser.add_argument('--win_size', type=int, default=168)  # for pamap2 dataset
    # parser.add_argument('--win_step', type=int, default=32)  # for pamap2 dataset
    # parser.add_argument('--test_win', type=int, default=168)  # for pamap2 dataset
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--need_logs', type=bool, default=True)
    parser.add_argument('--train_on_gpu', type=bool, default=False)

    args = parser.parse_args()
    if args.epochs < 1 or args.best_models < 1 or args.noob_models < 0:
        parser.error('--epochs and --best_models must be positive, and --noob_models must be non-negative')
    if args.resume is not None and not args.resume.is_dir():
        parser.error('--resume must point to an existing run directory')
    if args.seed is not None and not 0 <= args.seed < 2 ** 32:
        parser.error('--seed must be between 0 and 4294967295')

    if args.epoch_wise:
        args.mixup = True
        args.dynamic_data = True
        args.drop_channel = True

    if args.c_drop_schedule != 'fixed' and not args.drop_channel:
        parser.error('--c-drop-schedule requires C-Drop to be enabled with --epoch_wise=True or --drop_channel=True')
    if args.c_drop_schedule in POSTMIX_MODES and not args.mixup:
        parser.error('Post-mix C-Drop requires Mix-up')
    if args.c_drop_schedule in DISTILLATION_MODES and (
        args.dataset != 1 or args.model_name != 'CNN-3L' or args.win_size != 32 or args.seed is None
    ):
        parser.error('Distillation requires OPP, CNN-3L, a 32-sample window and --seed matching a completed fixed run')

    return args
