"""Resume only the independent full-q experiment; preserve the base trainer."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import tqdm

from trainers.colddiff_trainer import ColdDiffTrainer
from utilities.fullq_resume import (adam_global_iteration, atomic_torch_save, capture_rng,
                                   load_checkpoint, restore_rng, seed_legacy_resume, validate_bundle)
from utilities.quantile_uq import model_config


class FullQResumeTrainer(ColdDiffTrainer):
    def __init__(self, opt, net, origin_record, loss_type='l2'):
        if opt.dist or opt.uncertainty_method != 'qutcc_fullq':
            raise ValueError('This recovery entry supports single-GPU qutcc_fullq only')
        opt.resume = opt.resume_opt = True
        if opt.fullq_resume_bundle:
            opt.net_checkpath = opt.opt_checkpath = opt.fullq_resume_bundle
        else:
            if not (opt.net_checkpath and opt.opt_checkpath and opt.fullq_resume_ema):
                raise ValueError('Legacy recovery requires model, optimizer and EMA from the same epoch')
        super().__init__(opt, net, loss_type=loss_type)
        self.origin_record = origin_record
        self._best_payload = None

    def load_model(self, net=None, net_checkpath=None, output=False, ddp_model=False):
        saved = load_checkpoint(net_checkpath or self.opt.net_checkpath)
        if saved.get('quantile_config') != model_config(self.opt):
            raise ValueError('Resume model configuration mismatch')
        target = net if net is not None else self.net
        target.load_state_dict(saved['net_param'], strict=True)
        print('[Resume] loaded model epoch {}'.format(saved['epoch']), flush=True)
        return target if output else None

    @staticmethod
    def save_checkpoint(param, path, name, epoch):
        atomic_torch_save(param, Path(path) / (name + '_{}_epoch.pkl'.format(epoch)))

    def save_model(self, net=None, net_name='', best_val_model=False, ddp_model=False):
        super().save_model(net, net_name, best_val_model, ddp_model)
        if best_val_model and net_name == 'colddiff':
            self._best_payload = load_checkpoint(self._best_path())

    def _best_path(self):
        return Path(self.checkpoint_path) / (self.opt.checkpoint_dir + '-net-colddiff_best_epoch.pkl')

    def _reference_validation_loss(self, candidate):
        # Establish the historical best on validation only, without touching test data.
        original = {key: value.detach().cpu().clone() for key, value in self.net.state_dict().items()}
        states = [(module, module.training) for module in self.net.modules()]
        losses = []
        try:
            self.net.load_state_dict(candidate['net_param'], strict=True)
            self.net.eval()
            device = next(self.net.parameters()).device
            with torch.no_grad():
                loader = (tqdm.tqdm(self.val_loader, desc='Resume historical best', ncols=75)
                          if self.opt.use_tqdm else self.val_loader)
                for index, sequence in enumerate(loader):
                    if self.opt.val_max_batches and index >= self.opt.val_max_batches:
                        break
                    sequence = sequence.to(device)
                    b, length, channels, height, width = sequence.shape
                    sparse, reference = self.generate_sparse_and_gt_data(
                        sequence.reshape(b * length, channels, height, width), self.net.view_list[-1])
                    sparse = sparse.reshape(b, length, channels, height, width)
                    prediction = self.net.sample(sparse, self.net.num_timesteps - 1)[0][:, 1]
                    target = reference.reshape_as(sparse)[:, 1]
                    losses.append(float(self.criterion(prediction, target).item()))
            if not losses or not np.isfinite(losses).all():
                raise ValueError('Cannot evaluate historical best validation loss')
            return float(np.mean(losses))
        finally:
            self.net.load_state_dict(original, strict=True)
            for module, state in states:
                module.training = state

    def resume_opt(self):
        opt = self.opt
        saved = load_checkpoint(opt.opt_checkpath)
        model = saved if opt.net_checkpath == opt.opt_checkpath else load_checkpoint(opt.net_checkpath)
        epoch = int(saved['epoch'])
        if int(model['epoch']) != epoch:
            raise ValueError('Do not mix best weights with an optimizer from another epoch')
        if opt.fullq_resume_bundle:
            validate_bundle(saved)
            ema_param = saved['ema_param']
            self.resume_iter = int(saved['iter'])
        else:
            ema = load_checkpoint(opt.fullq_resume_ema)
            if int(ema['epoch']) != epoch or ema.get('quantile_config') != model_config(opt):
                raise ValueError('EMA does not match model/optimizer epoch or configuration')
            ema_param = ema['net_param']
            self.resume_iter = adam_global_iteration(saved['optimizer'])
        self.optimizer.load_state_dict(saved['optimizer'])
        if self.scheduler is None:
            if saved.get('scheduler') is not None:
                raise ValueError('Saved scheduler is not disabled')
        else:
            if saved.get('scheduler') is None:
                raise ValueError('No scheduler state available')
            self.scheduler.load_state_dict(saved['scheduler'])
        self.ema_net.load_state_dict(ema_param, strict=True)
        self.epoch = epoch + 1
        self.resume_iter = int(self.resume_iter)

        if opt.fullq_resume_bundle:
            self.best_val_loss = float(saved['best_val_loss'])
            self._best_payload = saved['best_model']
            restore_rng(saved['rng'])
            rng_restored = True
        else:
            candidate = model
            if opt.fullq_resume_best:
                try:
                    other = load_checkpoint(opt.fullq_resume_best)
                    if other.get('quantile_config') != model_config(opt):
                        raise ValueError('Historical best model configuration differs')
                    candidate = other
                except (OSError, RuntimeError, ValueError, EOFError) as error:
                    print('[Resume] historical best unavailable; using paired model: {}'.format(error), flush=True)
            print('[Resume] checking historical best on validation; this may take time.', flush=True)
            self.best_val_loss = self._reference_validation_loss(candidate)
            self._best_payload = candidate
            seed_legacy_resume(3407)
            rng_restored = False
            print('[Resume] old files have no RNG snapshot; seeded continuation, not bitwise recovery.', flush=True)
        if self._best_payload is not None:
            atomic_torch_save(self._best_payload, self._best_path())
        status = {'completed_epoch_zero_based': epoch, 'completed_rounds': epoch + 1,
                  'next_epoch_zero_based': self.epoch, 'next_round': self.epoch + 1,
                  'global_iteration': self.resume_iter, 'rng_restored': rng_restored,
                  'best_val_loss': self.best_val_loss,
                  'historical_best_epoch': int(self._best_payload['epoch']) if self._best_payload else None,
                  'optimizer_lrs': [group['lr'] for group in self.optimizer.param_groups],
                  'scheduler_last_epoch': getattr(self.scheduler, 'last_epoch', None)}
        Path(self.checkpoint_path).mkdir(parents=True, exist_ok=True)
        (Path(self.checkpoint_path) / 'resume_status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        print('[Resume] ' + json.dumps(status), flush=True)

    def save_training_state(self):
        if not math.isfinite(self.best_val_loss):
            raise ValueError('Cannot snapshot an undefined validation best')
        state = {'resume_version': 1, 'net_param': self.net.state_dict(),
                 'ema_param': self.ema_net.state_dict(), 'optimizer': self.optimizer.state_dict(),
                 'scheduler': self.scheduler.state_dict() if self.scheduler is not None else None,
                 'epoch': self.epoch, 'iter': self.iter, 'best_val_loss': self.best_val_loss,
                 'best_model': self._best_payload, 'rng': capture_rng(),
                 'quantile_config': model_config(self.opt), 'origin_record': self.origin_record}
        atomic_torch_save(state, Path(self.checkpoint_path) / 'last_training_state.pt', keep_previous=True)
        print('[Resume] atomic state saved after round {}'.format(self.epoch + 1), flush=True)
