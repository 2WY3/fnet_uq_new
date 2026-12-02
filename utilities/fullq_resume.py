"""Trusted local checkpoint recovery and power-loss-resistant epoch snapshots."""
import inspect
import math
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch


def load_checkpoint(path):
    # Only use this on checkpoints created by this experiment, never untrusted files.
    options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        options['weights_only'] = False
    return torch.load(str(path), **options)


def atomic_torch_save(value, path, keep_previous=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if keep_previous and path.is_file():
            previous = path.with_name(path.stem + '.previous' + path.suffix)
            previous_temp = Path(temporary + '.previous')
            shutil.copyfile(str(path), str(previous_temp))
            with previous_temp.open('r+b') as stream:
                os.fsync(stream.fileno())
            os.replace(str(previous_temp), str(previous))
        os.replace(temporary, str(path))
        if hasattr(os, 'O_DIRECTORY'):
            directory = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda'):
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Saved CUDA RNG device count differs; use the original visible-device count')
        torch.cuda.set_rng_state_all(state['cuda'])


def seed_legacy_resume(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def adam_global_iteration(optimizer_state):
    steps = []
    for value in optimizer_state['state'].values():
        if 'step' in value:
            step = float(value['step'])
            if not math.isfinite(step) or step < 0 or step != int(step):
                raise ValueError('Invalid Adam step counter')
            steps.append(int(step))
    if not steps or max(steps) == 0:
        raise ValueError('No Adam step counters; cannot recover EPCT/EMA global iteration safely')
    return max(steps)


def inspect_legacy_pair(directory, name='fnet_uq_qutcc_fullq'):
    directory = Path(directory)
    optimizer_path = directory / (name + '-opt-colddiff_latest_epoch.pkl')
    if not optimizer_path.is_file():
        raise ValueError('No saved optimizer: ' + str(optimizer_path))
    optimizer = load_checkpoint(optimizer_path)
    epoch = int(optimizer['epoch'])
    model_path = directory / (name + '-net-colddiff_{}_epoch.pkl'.format(epoch))
    ema_path = directory / (name + '-net-colddiff_ema_{}_epoch.pkl'.format(epoch))
    config = None
    for label, path in [('model', model_path), ('EMA', ema_path)]:
        if not path.is_file():
            raise ValueError('No matching {} checkpoint at epoch {}: {}'.format(label, epoch, path))
        saved = load_checkpoint(path)
        if int(saved['epoch']) != epoch:
            raise ValueError('Model/EMA/optimizer epoch mismatch')
        current = saved.get('quantile_config')
        if not current or current.get('uncertainty_method') != 'qutcc_fullq':
            raise ValueError('Recovery requires a trained qutcc_fullq checkpoint')
        if config is not None and config != current:
            raise ValueError('Model and EMA configuration mismatch')
        config = current
    return {'completed_epoch': epoch, 'next_epoch': epoch + 1,
            'model': str(model_path.resolve()), 'ema': str(ema_path.resolve()),
            'optimizer': str(optimizer_path.resolve()),
            'global_iteration': adam_global_iteration(optimizer['optimizer']), 'quantile_config': config}


def validate_bundle(state):
    required = {'net_param', 'ema_param', 'optimizer', 'scheduler', 'epoch', 'iter',
                'rng', 'best_val_loss', 'best_model', 'origin_record', 'quantile_config'}
    if state.get('resume_version') != 1 or not required.issubset(state):
        raise ValueError('Incomplete full-q resume state')
    if state['quantile_config'].get('uncertainty_method') != 'qutcc_fullq':
        raise ValueError('Not a full-backbone checkpoint')
    if int(state['epoch']) < 0 or int(state['iter']) < 0:
        raise ValueError('Invalid saved training counters')
