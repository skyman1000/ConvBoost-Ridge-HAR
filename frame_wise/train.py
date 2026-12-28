import os
import random
import time
from functools import partial
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from Utils.utils import valid_process, frame_compute_acc, get_unlabel_data, mixup_data, MixUpLoss, get_run_name_prefix
from cfg_data import POSTMIX_MODES, TIMED_C_DROP_SCHEDULES


PERSISTENT_GROUP_SIZE = 8


def channel_drop_cap(n_channels, schedule, epoch, epochs):
    # The original randint upper bound is exclusive.
    original_cap = max(0, int(n_channels * 0.2) - 1)
    if schedule in ('matched', 'postmix-low'):
        return round(original_cap / 2)
    if schedule == 'linear':
        return round(original_cap * epoch / max(1, epochs - 1))
    if schedule in ('ramp-hold', 'reverse-ramp'):
        ramp_steps = max(1, ceil(epochs / 5) - 1)
        position = epochs - 1 - epoch if schedule == 'reverse-ramp' else epoch
        return round(original_cap * min(position, ramp_steps) / ramp_steps)
    return original_cap


def apply_channel_dropout(inputs, cap, rng, group_size=1):
    for offset in range(0, len(inputs), group_size):
        count = rng.randint(0, cap + 1)
        start = rng.randint(0, inputs.shape[2] - count)
        inputs[offset:offset + group_size, :, start:start + count] = 0


class Trainer(object):
    def __init__(self, data, model, optimizer, criterion, args, root_result_path, DEVICE):
        super(Trainer, self).__init__()
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.data = data
        self.model_name = args.model_name
        self.results = np.empty([0, 4], dtype=np.float32)
        self.batch_size = args.batch_size
        self.valid_loader = data.valid_data()
        self.args = args
        self.noob_models = args.noob_models
        self.root_result_path = root_result_path
        self.DEVICE = DEVICE

    def train(self, args):
        self.frame_wise_train(args)

    def validation(self):
        if not self.args.validation_eval:
            with torch.no_grad():
                return valid_process(self.model, self.valid_loader, self.DEVICE)

        self.model.eval()
        try:
            with torch.no_grad():
                return valid_process(self.model, self.valid_loader, self.DEVICE)
        finally:
            self.model.train()

    def save_results(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as output:
            np.save(output, self.results)
        os.replace(temporary, path)

    def resume_training(self, model_directory, experiment, result_path, settings):
        prefix = experiment + '_'
        ranked = {
            int(path.name[len(prefix):]): path
            for path in model_directory.glob(prefix + '*')
            if path.is_file() and path.name[len(prefix):].isdigit()
        }
        warmup = model_directory / (experiment + '.warmup')
        if ranked:
            checkpoint_path = ranked[max(ranked)]
        elif warmup.is_file():
            checkpoint_path = warmup
        else:
            raise ValueError(f'No checkpoint for {experiment} in {model_directory}')

        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        completed = checkpoint['epoch']
        if completed > self.args.epochs:
            raise ValueError(f'--epochs is the total target and must be at least {completed}')
        if 'training_settings' in checkpoint:
            legacy_defaults = {'c_drop_schedule': 'fixed', 'seed': None, 'validation_eval': False}
            mismatches = [
                name for name, value in settings.items()
                if checkpoint['training_settings'].get(name, legacy_defaults.get(name)) != value
            ]
            if mismatches:
                raise ValueError('Resume requires matching training settings: ' + ', '.join(mismatches))
            self.results = checkpoint['results'].numpy()
        else:
            if self.args.validation_eval or self.args.seed is not None or self.args.c_drop_schedule != 'fixed':
                raise ValueError('Legacy checkpoints require the original C-Drop, seed and validation settings')
            if not model_directory.parent.name.startswith(get_run_name_prefix(self.args)):
                raise ValueError('Legacy run directory does not match the model, dataset or booster settings')
            legacy_results = np.load(result_path)
            saved_epochs = [index for index in ranked if index < completed]
            self.results = legacy_results[np.isin(legacy_results[:, 0], saved_epochs)]
            if not np.any(self.results[:, 0] == completed - 1):
                raise ValueError(f'Legacy checkpoint is missing validation scores: {checkpoint_path}')
            print('Legacy checkpoint: original random states and training settings were not saved.')

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'rng' in checkpoint:
            rng = checkpoint['rng']
            random.setstate(rng['python'])
            np.random.set_state((rng['numpy'][0], np.asarray(rng['numpy'][1], dtype=np.uint32), *rng['numpy'][2:]))
            torch.set_rng_state(rng['torch'])
            if self.DEVICE.type == 'cuda' and rng['cuda'] is not None:
                torch.cuda.set_rng_state(rng['cuda'], self.DEVICE)
        if len(self.results):
            self.save_results(result_path)
        print(f'Resumed after epoch {completed} from {checkpoint_path}')
        return completed

    def save_checkpoint(self, epoch, path, settings):
        numpy_rng = np.random.get_state()
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_settings': settings,
            'results': torch.from_numpy(self.results),
            'rng': {
                'python': random.getstate(),
                'numpy': (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state(self.DEVICE) if self.DEVICE.type == 'cuda' else None,
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)

    def frame_wise_train(self, args):
        self.model_name = self.model_name + '_Framewise'

        if args.train_on_gpu:
            self.model = self.model.to(self.DEVICE)
            self.criterion = self.criterion.to(self.DEVICE)

        run_path = Path(self.root_result_path)
        experiment = f'{self.model_name}_{self.data.DB}'
        result_path = run_path / 'results' / (experiment + '.npy')
        model_directory = run_path / 'saved_models'
        settings = {
            name: value for name, value in vars(args).items()
            if name not in {'resume', 'output_root', 'epochs', 'best_models', 'need_logs', 'train_on_gpu', 'epoch_wise'}
        }
        if args.c_drop_schedule in TIMED_C_DROP_SCHEDULES:
            settings['schedule_epochs'] = args.epochs
        postmix = None
        if args.c_drop_schedule in POSTMIX_MODES:
            raise ValueError('Not supported in this clean reproduction package.')
        start_epoch = 0
        if getattr(args, 'resume', None):
            start_epoch = self.resume_training(model_directory, experiment, result_path, settings)

        persistent = args.drop_channel and args.c_drop_schedule == 'persistent'
        if persistent:
            print(f'C-Drop mask shared across {PERSISTENT_GROUP_SIZE} adjacent windows before bootstrapping')
        for epoch in range(start_epoch, args.epochs):
            if args.drop_channel:
                drop_cap = channel_drop_cap(self.data.DB, args.c_drop_schedule, epoch, args.epochs)
                # Keep the R-Frame and bootstrap RNG aligned across schedules in seeded runs.
                drop_rng = np.random if args.seed is None else np.random.RandomState([args.seed, epoch])
                print(f'Epoch {epoch + 1}/{args.epochs} C-Drop cap: {drop_cap}/{self.data.DB}')
            if persistent:
                mask = partial(apply_channel_dropout, cap=drop_cap, rng=drop_rng, group_size=PERSISTENT_GROUP_SIZE)
                train_loader = self.data.train_data(window_transform=mask)
            else:
                train_loader = self.data.train_data()
            y_pred_total = []
            y_total = []
            train_loss = 0
            self.model.train()
            epoch_start_time = time.time()

            for index, (sample, target) in enumerate(train_loader):
                inputs, targets = sample.to(self.DEVICE).float(), target.to(self.DEVICE).long()

                if args.drop_channel and not persistent and postmix is None:
                    apply_channel_dropout(inputs, drop_cap, drop_rng)

                # if args.train_on_gpu:
                #     inputs = torch.Tensor(inputs).cuda()
                #     if args.mixup:
                #         inputs_unlabel = torch.Tensor(inputs_unlabel).cuda()
                #     targets = torch.LongTensor(targets).cuda()

                self.optimizer.zero_grad()

                if args.mixup:
                    inputs, y_a_y_b_lam = mixup_data(inputs, targets, self.DEVICE, 0.8)

                guidance = None
                if postmix is not None:
                    inputs, guidance = postmix.apply(inputs, drop_rng)

                y_pred = self.model(inputs)
                y_total.append(targets.detach().cpu())
                y_pred_total.append(y_pred.detach().cpu())

                if args.mixup:
                    criterion = MixUpLoss(self.criterion)
                    loss = criterion(y_pred, y_a_y_b_lam)
                else:
                    loss = self.criterion(y_pred, targets)

                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            y_pred_total = torch.cat(y_pred_total, 0)
            y_total = torch.cat(y_total, 0)
            train_acc_total = frame_compute_acc(y_pred_total, y_total)

            # validation part
            valid_f1, valid_f1_weighted = self.validation()

            print("Epoch {}/{}....\n".format(epoch + 1, args.epochs),
                  "Average Train Loss: {:.4f}".format(train_loss),
                  "Average Train Acc: {:.4f}\n".format(train_acc_total),
                  "Valid Mean F1: {:.4f}".format(valid_f1), "Valid Weighted F1: {:.4f}\n".format(valid_f1_weighted),
                  )

            epoch_end_time = int(time.time() - epoch_start_time)
            print('epoch {} end time: {:02d}:{:02d}:{:02d}'.format(epoch + 1, epoch_end_time // 3600,
                                                                   (epoch_end_time % 3600 // 60),
                                                                   epoch_end_time % 60))

            # A checkpoint contains the validation history. Publish it before the results cache.
            checkpoint_path = model_directory / (experiment + '.warmup')
            if epoch >= self.noob_models:
                epoch_results = np.array(
                    [epoch, train_acc_total, valid_f1, valid_f1_weighted])
                self.results = np.float32(np.vstack((self.results, epoch_results)))
                checkpoint_path = model_directory / f'{experiment}_{epoch}'
            self.save_checkpoint(epoch, checkpoint_path, settings)
            if epoch >= self.noob_models:
                self.save_results(result_path)
                (model_directory / (experiment + '.warmup')).unlink(missing_ok=True)
            print(f'Checkpoint saved to {checkpoint_path}')
