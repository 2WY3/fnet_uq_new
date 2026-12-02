import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Variant:
    name: str
    fnet_mode: str
    freq: bool
    uq: bool
    label: str
    checkpoint_variant: Optional[str] = None
    trainable: bool = True
    freq_artifact_weight: Optional[float] = None
    use_uncertainty_sampling: bool = True


COMPACT_VARIANTS = [
    Variant('cvgdiff_unified', 'off', False, False, 'Unified w/o modules'),
    Variant('fnet', 'lowpass', False, False, '+FNet'),
    Variant('freq', 'off', True, False, '+Freq'),
    Variant('fnet_freq', 'lowpass', True, False, '+FNet+Freq'),
    Variant('full', 'lowpass', True, True, 'Full'),
]

FULL_VARIANTS = [
    Variant('cvgdiff_unified', 'off', False, False, 'Unified w/o modules'),
    Variant('fnet', 'lowpass', False, False, '+FNet'),
    Variant('freq', 'off', True, False, '+Freq'),
    Variant('uq', 'off', False, True, '+UQ'),
    Variant('fnet_freq', 'lowpass', True, False, '+FNet+Freq'),
    Variant('fnet_uq', 'lowpass', False, True, '+FNet+UQ'),
    Variant('freq_uq', 'off', True, True, '+Freq+UQ'),
    Variant('full', 'lowpass', True, True, 'Full'),
]

MECHANISM_VARIANTS = [
    Variant(
        'full_wo_uq_sampling',
        'lowpass',
        True,
        True,
        'Full w/o UQ sampling',
        checkpoint_variant='full',
        trainable=False,
        use_uncertainty_sampling=False,
    ),
    Variant(
        'freq_img_only',
        'off',
        True,
        False,
        '+Freq image only',
        freq_artifact_weight=0.0,
    ),
]

VARIANT_MATRICES = {
    'compact': COMPACT_VARIANTS,
    'full': FULL_VARIANTS,
    'mechanism': MECHANISM_VARIANTS,
    'all': FULL_VARIANTS + MECHANISM_VARIANTS,
}


def get_variants(matrix, selected_names=None):
    variants = VARIANT_MATRICES[matrix]
    if not selected_names:
        return variants

    by_name = {variant.name: variant for variant in variants}
    missing = [name for name in selected_names if name not in by_name]
    if missing:
        raise ValueError(
            f'Unknown variant(s): {", ".join(missing)}. '
            f'Available for {matrix}: {", ".join(by_name)}'
        )
    return [by_name[name] for name in selected_names]


def repo_root():
    return Path(__file__).resolve().parents[1]


def checkpoint_root(args):
    if args.checkpoint_root:
        return Path(args.checkpoint_root)
    return Path(args.res_dir) / 'cvgdiff' / 'ckpt'


def result_root(args):
    if args.result_root:
        return Path(args.result_root)
    return Path(args.res_dir) / 'cvgdiff' / 'ablation_results'


def best_checkpoint_path(args, variant):
    ckpt_root = checkpoint_root(args)
    checkpoint_variant = variant.checkpoint_variant or variant.name
    filename = f'{checkpoint_variant}-net-colddiff_best_epoch.pkl'
    return ckpt_root / checkpoint_variant / filename


def add_module_flags(command, args, variant):
    command.extend(['--fnet_mode', variant.fnet_mode])

    if variant.fnet_mode == 'off':
        command.extend(['--warp_weight', '0.0'])
    else:
        command.extend([
            '--use_lowpass_fnet',
            '--use_lowpass_warp_loss',
            '--lowpass_cutoff',
            str(args.lowpass_cutoff),
            '--warp_weight',
            str(args.warp_weight),
        ])

    if variant.freq:
        freq_artifact_weight = (
            args.freq_artifact_weight
            if variant.freq_artifact_weight is None
            else variant.freq_artifact_weight
        )
        command.extend([
            '--freq_loss_weight',
            str(args.freq_loss_weight),
            '--freq_artifact_weight',
            str(freq_artifact_weight),
            '--freq_band_center',
            str(args.freq_band_center),
            '--freq_band_width',
            str(args.freq_band_width),
        ])
    else:
        command.extend(['--freq_loss_weight', '0.0', '--freq_artifact_weight', '0.0'])

    if variant.uq:
        command.extend([
            '--use_uncertainty',
            '--uncertainty_loss_weight',
            str(args.uncertainty_loss_weight),
            '--uncertainty_reg_weight',
            str(args.uncertainty_reg_weight),
            '--uncertainty_hf_cutoff',
            str(args.uncertainty_hf_cutoff),
            '--use_uncertainty_warp_gate',
            '--use_uncertainty_context',
            '--context_bank_size',
            str(args.context_bank_size),
        ])
        if variant.use_uncertainty_sampling:
            command.extend([
                '--use_uncertainty_sampling',
                '--uncertainty_sampling_threshold',
                str(args.uncertainty_sampling_threshold),
            ])


def train_command(args, variant):
    command = [
        sys.executable,
        'colddiff_main.py',
        '--epochs',
        str(args.epochs),
        '--lr',
        str(args.lr),
        '--optimizer',
        args.optimizer,
        '--dataset_name',
        args.dataset_name,
        '--dataset_shape',
        str(args.dataset_shape),
        '--network',
        args.network,
        '--loss',
        args.loss,
        '--trainer_mode',
        'train',
        '--checkpoint_root',
        str(checkpoint_root(args)),
        '--checkpoint_dir',
        variant.name,
        '--dataset_path',
        args.train_dataset_path,
        '--batch_size',
        str(args.batch_size),
        '--num_workers',
        str(args.num_workers),
        '--log_interval',
        str(args.log_interval),
        '--val_interval',
        str(args.val_interval),
        '--save_epochs',
        str(args.save_epochs),
        '--run_name',
        f'ablation_{variant.name}',
    ]
    add_module_flags(command, args, variant)

    if args.use_tqdm:
        command.append('--use_tqdm')
    if args.use_wandb:
        command.extend([
            '--use_wandb',
            '--wandb_project',
            args.wandb_project,
            '--wandb_entity',
            args.wandb_entity,
            '--wandb_root',
            str(Path(args.res_dir) / 'cvgdiff' / 'wandb'),
            '--wandb_dir',
            variant.name,
        ])
    return command


def test_command(args, variant, view):
    checkpoint = best_checkpoint_path(args, variant)
    save_name = f'{variant.name}/test_{view}v'
    command = [
        sys.executable,
        'colddiff_main.py',
        '--num_views',
        str(view),
        '--dataset_name',
        args.dataset_name,
        '--dataset_shape',
        str(args.dataset_shape),
        '--network',
        args.network,
        '--trainer_mode',
        'test',
        '--split',
        'test',
        '--dataset_path',
        args.test_dataset_path,
        '--net_checkpath',
        str(checkpoint),
        '--tester_save_path',
        str(result_root(args)),
        '--tester_save_name',
        save_name,
        '--budget_ratio',
        str(args.budget_ratio),
        '--time_back_ssim_threshold',
        str(args.time_back_ssim_threshold),
        '--refine_budget',
        str(args.refine_budget),
    ]
    add_module_flags(command, args, variant)

    if args.tester_save_image:
        command.append('--tester_save_image')
    return command


def print_command(command, args):
    env_text = f'CUDA_VISIBLE_DEVICES={args.gpu} '
    printable_command = ' '.join(shlex.quote(str(part)) for part in command)
    print(env_text + printable_command)


def run_command(command, args):
    print_command(command, args)
    if args.dry_run:
        return

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    subprocess.run(command, cwd=repo_root(), env=env, check=True)


def run_train(args, variants):
    if not args.train_dataset_path:
        raise ValueError('--train_dataset_path is required for --stage train or both')

    for variant in variants:
        if not variant.trainable:
            source = variant.checkpoint_variant or variant.name
            print(f'[skip] {variant.name} reuses the {source} checkpoint; no training is needed.')
            continue
        if args.skip_existing and best_checkpoint_path(args, variant).exists():
            print(f'[skip] Existing checkpoint found for {variant.name}')
            continue
        run_command(train_command(args, variant), args)


def run_test(args, variants):
    if not args.test_dataset_path:
        raise ValueError('--test_dataset_path is required for --stage test or both')

    for variant in variants:
        checkpoint = best_checkpoint_path(args, variant)
        if not args.dry_run and not checkpoint.exists():
            raise FileNotFoundError(
                f'Missing checkpoint for {variant.name}: {checkpoint}. '
                'Run training first or set --checkpoint_root.'
            )
        for view in args.views:
            run_command(test_command(args, variant, view), args)


def run_collect(args, variants):
    if args.dry_run:
        variant_names = ', '.join(variant.name for variant in variants)
        source_root = result_root(args)
        output_dir = Path(args.collect_output_dir) if args.collect_output_dir else result_root(args)
        print(
            f'[dry-run] collect matrix={args.matrix}, variants={variant_names}, '
            f'views={args.views}, source={source_root}, output={output_dir}'
        )
        return

    from collect_ablation_results import collect_results

    collect_results(
        res_dir=args.res_dir,
        matrix=args.matrix,
        views=args.views,
        variants=[variant.name for variant in variants],
        network=args.network,
        window=args.collect_window,
        result_root_arg=args.result_root,
        output_dir_arg=args.collect_output_dir,
    )


def build_parser():
    parser = argparse.ArgumentParser(description='Run reproducible CvG-Diff ablation experiments.')
    parser.add_argument('--stage', choices=['train', 'test', 'both', 'collect'], required=True)
    parser.add_argument('--matrix', choices=['compact', 'full', 'mechanism', 'all'], default='compact')
    parser.add_argument('--variants', nargs='*', default=None,
                        help='Optional subset of variant names from the selected matrix.')
    parser.add_argument('--views', nargs='+', type=int, default=[18, 36, 72])

    parser.add_argument('--train_dataset_path', default='')
    parser.add_argument('--test_dataset_path', default='')
    parser.add_argument('--res_dir', required=True)
    parser.add_argument('--checkpoint_root', default='')
    parser.add_argument('--result_root', default='')
    parser.add_argument('--collect_output_dir', default='')
    parser.add_argument('--collect_window', default='(3000,500)')

    parser.add_argument('--dataset_name', default='aapm')
    parser.add_argument('--dataset_shape', type=int, default=256)
    parser.add_argument('--network', default='CvG-Diff')
    parser.add_argument('--loss', default='l2')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=4e-5)
    parser.add_argument('--optimizer', default='adam')
    parser.add_argument('--log_interval', type=int, default=200)
    parser.add_argument('--val_interval', type=int, default=3)
    parser.add_argument('--save_epochs', type=int, default=10)

    parser.add_argument('--budget_ratio', type=int, default=2)
    parser.add_argument('--refine_budget', type=int, default=4)
    parser.add_argument('--time_back_ssim_threshold', type=float, default=0.97)

    parser.add_argument('--lowpass_cutoff', type=float, default=0.25)
    parser.add_argument('--warp_weight', type=float, default=1.0)
    parser.add_argument('--freq_loss_weight', type=float, default=0.02)
    parser.add_argument('--freq_artifact_weight', type=float, default=0.5)
    parser.add_argument('--freq_band_center', type=float, default=0.10)
    parser.add_argument('--freq_band_width', type=float, default=0.80)
    parser.add_argument('--uncertainty_loss_weight', type=float, default=0.05)
    parser.add_argument('--uncertainty_reg_weight', type=float, default=0.01)
    parser.add_argument('--uncertainty_hf_cutoff', type=float, default=0.25)
    parser.add_argument('--context_bank_size', type=int, default=128)
    parser.add_argument('--uncertainty_sampling_threshold', type=float, default=0.25)

    parser.add_argument('--gpu', default='0')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--skip_existing', action='store_true')
    parser.add_argument('--use_tqdm', action='store_true')
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--wandb_project', default='CvG-Diff')
    parser.add_argument('--wandb_entity', default='herlocked')
    parser.add_argument('--tester_save_image', action='store_true')
    return parser


def main():
    args = build_parser().parse_args()
    variants = get_variants(args.matrix, args.variants)

    if args.stage in {'train', 'both'}:
        run_train(args, variants)
    if args.stage in {'test', 'both'}:
        run_test(args, variants)
    if args.stage == 'collect':
        run_collect(args, variants)


if __name__ == '__main__':
    main()
