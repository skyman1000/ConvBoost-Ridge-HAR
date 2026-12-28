import random
import sys
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch import nn

from Utils.logger import Logger
from Utils.utils import get_root_result_path, init_weights_orthogonal
from cfg_data import get_args
from data.data_loader import HARDataLoader
from ensemble import EnsembleTool
from models.model import select_model
from train import Trainer


def main(args, root_result_path, DEVICE):
    if args.seed is not None:
        set_seed(args.seed)
    print(f'Seed: {args.seed}, C-Drop schedule: {args.c_drop_schedule if args.drop_channel else "off"}, '
          f'validation eval mode: {args.validation_eval}')
    # get data
    data = HARDataLoader(args)

    model = select_model(data, args, DEVICE)
    model.apply(init_weights_orthogonal)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    trainer = Trainer(data, model, optimizer, criterion, args, root_result_path, DEVICE)
    trainer.train(args)

    # ensemble models
    if len(trainer.results) < args.best_models:
        print(f'Skipping evaluation: {len(trainer.results)} saved models, {args.best_models} requested.')
        return
    ensemble_models = EnsembleTool(args, data.DB, criterion, root_result_path, DEVICE)
    ensemble_models.result_evaluate(data, model)


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)  # cpu
    torch.cuda.manual_seed_all(seed)  # gpu
    torch.backends.cudnn.deterministic = True


@contextmanager
def lock_run(run_directory):
    # Closing the file releases the lock, including after an interruption.
    with (Path(run_directory) / '.training.lock').open('a+b') as lock_file:
        try:
            if sys.platform == 'win32':
                import msvcrt
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'Cannot lock run directory {run_directory}: {error}') from error
        yield


if __name__ == '__main__':
    args = get_args()
    run_directory = args.resume.resolve().as_posix() + '/' if args.resume else get_root_result_path(args)
    with lock_run(run_directory):
        console = sys.stdout
        logger = None
        if args.need_logs:
            logger = Logger(Path(run_directory) / 'logs' / 'log.txt', append=bool(args.resume))
            sys.stdout = logger
        try:
            args.train_on_gpu = torch.cuda.is_available()
            device = torch.device('cuda:0' if args.train_on_gpu else 'cpu')
            print(f'Training on {device}')
            print(f'Run directory: {run_directory}')
            main(args, run_directory, device)
        finally:
            sys.stdout = console
            if logger is not None:
                logger.close()
