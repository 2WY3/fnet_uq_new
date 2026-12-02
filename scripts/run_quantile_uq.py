"""Train/test an independent, uncalibrated quantile-UQ experiment."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def get_parser(defaults=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['train', 'test', 'both'], default='both')
    parser.add_argument('--uncertainty_method', choices=['quantile', 'qutcc_fullq'], default='quantile')
    parser.add_argument('--fullq_epsilon', type=float, default=1e-4)
    parser.add_argument('--fullq_checkpoint', action='store_true', default=False)
    parser.add_argument('--no_fullq_checkpoint', action='store_false', dest='fullq_checkpoint')
    parser.add_argument('--train_dataset_path', default='')
    parser.add_argument('--test_dataset_path', default='')
    parser.add_argument('--output_dir', default='quantile_uq_output')
    parser.add_argument('--checkpoint', default='', help='test-only trained quantile checkpoint')
    parser.add_argument('--views', nargs='+', type=int, choices=[18, 36, 72], default=[18, 36, 72])
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=4e-5)
    parser.add_argument('--dataset_shape', type=int, default=256)
    parser.add_argument('--unet_dim', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--use_tqdm', action='store_true')
    parser.add_argument('--fnet_mode', choices=['off', 'plain', 'lowpass'], default='lowpass')
    parser.add_argument('--quantile_lower', type=float, default=0.1)
    parser.add_argument('--quantile_upper', type=float, default=0.9)
    parser.add_argument('--quantile_loss_weight', type=float, default=0.05)
    parser.add_argument('--quantile_hf_weight', type=float, default=0.05)
    parser.add_argument('--quantile_control_scale', type=float, default=0.02)
    parser.add_argument('--quantile_initial_width', type=float, default=0.02)
    parser.add_argument('--monitor_every', type=int, default=5)
    parser.add_argument('--monitor_samples', type=int, default=32)
    parser.add_argument('--monitor_view', type=int, choices=[18, 36, 72], default=36)
    parser.add_argument('--preview_limit', type=int, default=8)
    parser.add_argument('--display_max', type=float, default=0.05)
    parser.add_argument('--train_max_batches', type=int, default=0)
    parser.add_argument('--val_max_batches', type=int, default=0)
    parser.add_argument('--test_max_samples', type=int, default=0)
    parser.add_argument('--recon_quality_metrics', action='store_true',
                        help='report NMAE and NHFEN during testing')
    parser.add_argument('--dry_run', action='store_true')
    if defaults:
        parser.set_defaults(**defaults)
    return parser


def experiment_name(args):
    return 'fnet_uq_qutcc_fullq' if args.uncertainty_method == 'qutcc_fullq' else 'fnet_uq_quantile'


def checkpoint_path(args):
    if args.checkpoint:
        return Path(args.checkpoint).resolve()
    name = experiment_name(args)
    return Path(args.output_dir).resolve() / 'ckpt' / name / (name + '-net-colddiff_best_epoch.pkl')


def common_command(args):
    command = [sys.executable, str(ROOT / 'colddiff_main.py'),
               '--dataset_name', 'aapm', '--network', 'CvG-Diff', '--loss', 'l2',
               '--use_uncertainty', '--uncertainty_method', args.uncertainty_method,
               '--use_uncertainty_context', '--use_uncertainty_warp_gate',
               '--fnet_mode', args.fnet_mode, '--warp_weight', '1',
               '--freq_loss_weight', '0', '--freq_artifact_weight', '0',
               '--context_bank_size', '128', '--uncertainty_hf_cutoff', '0.25',
               '--lowpass_cutoff', '0.25']
    if args.fnet_mode == 'lowpass':
        command += ['--use_lowpass_fnet', '--use_lowpass_warp_loss']
    for key in ['dataset_shape', 'unet_dim', 'num_workers', 'quantile_lower', 'quantile_upper',
                'quantile_loss_weight', 'quantile_hf_weight', 'quantile_control_scale',
                'quantile_initial_width']:
        command += ['--' + key, str(getattr(args, key))]
    command += ['--quantile_preview_limit', str(args.preview_limit),
                '--quantile_display_max', str(args.display_max)]
    if args.use_tqdm:
        command.append('--use_tqdm')
    if args.uncertainty_method == 'qutcc_fullq':
        command += ['--fullq_epsilon', str(args.fullq_epsilon)]
        if args.fullq_checkpoint:
            command.append('--fullq_checkpoint')
    return command


def train_command(args):
    return common_command(args) + [
        '--trainer_mode', 'train', '--dataset_path', str(Path(args.train_dataset_path).resolve()),
        '--checkpoint_root', str(Path(args.output_dir).resolve() / 'ckpt'),
        '--checkpoint_dir', experiment_name(args), '--run_name', experiment_name(args),
        '--epochs', str(args.epochs), '--batch_size', str(args.batch_size), '--lr', str(args.lr),
        '--optimizer', 'adam', '--val_interval', '3', '--save_epochs', '10', '--log_interval', '200',
        '--quantile_monitor_every', str(args.monitor_every),
        '--quantile_monitor_samples', str(args.monitor_samples),
        '--quantile_monitor_view', str(args.monitor_view),
        '--train_max_batches', str(args.train_max_batches),
        '--val_max_batches', str(args.val_max_batches)]


def test_command(args, view):
    command = common_command(args) + [
        '--trainer_mode', 'test', '--split', 'test',
        '--dataset_path', str(Path(args.test_dataset_path).resolve()), '--num_views', str(view),
        '--net_checkpath', str(checkpoint_path(args)),
        '--tester_save_path', str(Path(args.output_dir).resolve() / 'test'),
        '--tester_save_name', 'test_{}v'.format(view),
        '--budget_ratio', '2', '--refine_budget', '4', '--time_back_ssim_threshold', '0.97',
        '--test_max_samples', str(args.test_max_samples)]
    if args.recon_quality_metrics:
        command.append('--recon_quality_metrics')
    return command


def validate_args(args):
    if args.stage == 'train' and args.recon_quality_metrics:
        raise ValueError('--recon_quality_metrics requires --stage test or both')
    if not math.isfinite(args.fullq_epsilon) or not 0 < args.fullq_epsilon < .5:
        raise ValueError('Require finite 0 < fullq_epsilon < .5')
    if not 0 < args.quantile_lower < 0.5 < args.quantile_upper < 1:
        raise ValueError('Require 0 < lower < 0.5 < upper < 1')
    for key in ['lr', 'quantile_loss_weight', 'quantile_hf_weight',
                'quantile_control_scale', 'quantile_initial_width', 'display_max']:
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            raise ValueError('Invalid ' + key)
    if min(args.lr, args.quantile_control_scale, args.display_max) <= 0 or args.quantile_initial_width <= 1e-6:
        raise ValueError('Learning rate, width scale, display range and initial width must be positive')
    if min(args.epochs, args.batch_size, args.monitor_samples) < 1:
        raise ValueError('Epochs, batch size and monitor sample count must be positive')
    if args.unet_dim % 32 or args.unet_dim < 32 or args.dataset_shape < 16 or args.dataset_shape % 8:
        raise ValueError('Use unet_dim >= 32 divisible by 32 and a square shape >= 16 divisible by 8')
    for key in ['num_workers', 'monitor_every', 'preview_limit', 'train_max_batches',
                'val_max_batches', 'test_max_samples']:
        if getattr(args, key) < 0:
            raise ValueError(key + ' must be nonnegative')
    if args.stage in ('train', 'both') and args.checkpoint:
        raise ValueError('--checkpoint is test-only; this runner trains new models from scratch')
    for key, needed in [('train_dataset_path', args.stage in ('train', 'both')),
                        ('test_dataset_path', args.stage in ('test', 'both'))]:
        if needed and not getattr(args, key):
            raise ValueError('--' + key + ' is required')
        if needed and not args.dry_run and not Path(getattr(args, key)).is_dir():
            raise ValueError('Dataset directory not found: ' + getattr(args, key))


def execute(command, args):
    print('CUDA_VISIBLE_DEVICES={} {}'.format(args.gpu, ' '.join(shlex.quote(str(v)) for v in command)), flush=True)
    if args.dry_run:
        return
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    record = {'time': datetime.datetime.now().isoformat(), 'command': command,
              'seed': 3407, 'calibrated': False, 'gpu': args.gpu,
              'source_sha256': {}}
    sources = ['colddiff_main.py', 'networks/colddiff.py', 'networks/diffunet.py',
               'trainers/colddiff_trainer.py', 'trainers/colddiff_tester.py',
               'utilities/quantile_uq.py', 'utilities/fullq_uq.py',
               'utilities/quantile_report.py', 'datasets/aapmmyo.py']
    if '--recon_quality_metrics' in command:
        sources.append('utilities/recon_quality.py')
    for name in sources:
        record['source_sha256'][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    with (output / 'commands.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record) + '\n')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    started = time.perf_counter()
    result = subprocess.run(command, cwd=str(ROOT), env=env)
    elapsed = time.perf_counter() - started
    with (output / 'execution_status.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'command': command, 'returncode': result.returncode,
                                 'elapsed_seconds': elapsed}) + '\n')
    print('Stage wall time (includes startup/diagnostics): {:.2f}s'.format(elapsed), flush=True)
    result.check_returncode()


def main(argv=None, defaults=None):
    parser = get_parser(defaults)
    args = parser.parse_args(argv)
    try:
        validate_args(args)
        checkpoint = checkpoint_path(args)
        if args.recon_quality_metrics and not args.dry_run:
            for view in args.views:
                directory = Path(args.output_dir).resolve() / 'test' / 'test_{}v'.format(view)
                if directory.is_dir() and any(directory.iterdir()):
                    raise ValueError('Test results already exist: {}. Use a new --output_dir.'.format(directory))
        if args.stage in ('train', 'both'):
            ckpt_dir = checkpoint.parent
            if not args.dry_run and ckpt_dir.exists() and any(ckpt_dir.glob('*.pkl')):
                raise ValueError('Checkpoint files already exist; use a new --output_dir to protect earlier runs')
            execute(train_command(args), args)
        if args.stage in ('test', 'both'):
            if not args.dry_run and not checkpoint.is_file():
                raise ValueError('Trained quantile checkpoint not found: ' + str(checkpoint))
            for view in args.views:
                execute(test_command(args, view), args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
