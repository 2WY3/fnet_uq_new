"""Full-backbone simultaneous quantile regression, without calibration.

References: QUTCC arXiv:2507.14760v2, Section 3.1; SQR NeurIPS 2019.
The independent L2 point head and CT feedback gates are local adaptations.
"""
from contextlib import contextmanager
import math
import inspect
import json
import os

import torch
from torch.utils.checkpoint import checkpoint


_CHECKPOINT_OPTIONS = ({'use_reentrant': False}
                       if 'use_reentrant' in inspect.signature(checkpoint).parameters else {})


def checkpoint_block(module, *tensors):
    if not torch.is_grad_enabled():
        return module(*tensors)
    return checkpoint(module, *tensors, preserve_rng_state=True, **_CHECKPOINT_OPTIONS)


def cuda_report():
    report = {'torch': str(torch.__version__), 'torch_cuda': torch.version.cuda,
              'cudnn': torch.backends.cudnn.version(),
              'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>'),
              'cuda_available': torch.cuda.is_available()}
    if report['cuda_available']:
        try:
            device = torch.cuda.current_device()
            report.update(logical_device=device, gpu=torch.cuda.get_device_name(device),
                          allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
                          reserved_mib=torch.cuda.memory_reserved(device) / 2**20,
                          peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
            if hasattr(torch.cuda, 'mem_get_info'):
                free, total = torch.cuda.mem_get_info(device)
                report.update(free_mib=free / 2**20, total_mib=total / 2**20)
        except RuntimeError as error:
            report['memory_query_error'] = str(error)
    return report


def print_cuda_report():
    print('[CUDA diagnostics] ' + json.dumps(cuda_report()), flush=True)


def validate_epsilon(epsilon):
    if not math.isfinite(epsilon) or not 0 < epsilon < .5:
        raise ValueError('Quantile sampling epsilon must be finite and in (0, .5)')


def quantile_vector(q, batch, reference):
    q = torch.as_tensor(q, dtype=reference.dtype, device=reference.device)
    if q.ndim == 0:
        q = q.expand(batch)
    if tuple(q.shape) != (batch,) or not torch.isfinite(q).all() or not ((q > 0) & (q < 1)).all():
        raise ValueError('Use one finite quantile in (0,1) per input image')
    return q


def continuous_pinball_loss(prediction, target, quantiles):
    if prediction.shape != target.shape:
        raise ValueError('Prediction and clean CT target shapes must match')
    q = torch.as_tensor(quantiles, dtype=prediction.dtype, device=prediction.device)
    if not torch.isfinite(q).all() or not ((q > 0) & (q < 1)).all():
        raise ValueError('Quantiles must be finite and in (0,1)')
    if q.ndim > prediction.ndim or tuple(q.shape) != tuple(prediction.shape[:q.ndim]):
        raise ValueError('Quantile shape must match leading prediction dimensions')
    q = q.reshape(tuple(q.shape) + (1,) * (prediction.ndim - q.ndim))
    error = target - prediction
    return torch.maximum(q * error, (q - 1) * error).mean()


def repair_endpoints(lower, upper):
    if lower.shape != upper.shape:
        raise ValueError('Endpoint shapes must match')
    return torch.minimum(lower, upper), torch.maximum(lower, upper)


@contextmanager
def deterministic_endpoints(module):
    """Do not retain endpoint graphs or consume dropout RNG during gate queries."""
    states = [(child, child.training) for child in module.modules()]
    try:
        module.eval()
        with torch.no_grad():
            yield
    finally:
        for child, state in states:
            child.training = state
