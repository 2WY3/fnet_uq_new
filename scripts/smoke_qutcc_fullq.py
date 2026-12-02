"""Real CUDA/torch-radon smoke test, not a synthetic CPU physics substitute."""
import argparse
import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_qutcc_fullq import main


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train_dataset_path', required=True)
    parser.add_argument('--test_dataset_path', required=True)
    parser.add_argument('--output_dir', default='')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--dataset_shape', type=int, default=64)
    parser.add_argument('--unet_dim', type=int, default=32)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    output = args.output_dir or str(ROOT / ('fullq_smoke_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
    command = ['--stage', 'both', '--train_dataset_path', args.train_dataset_path,
               '--test_dataset_path', args.test_dataset_path, '--output_dir', output,
               '--gpu', args.gpu, '--epochs', '2', '--batch_size', '1',
               '--dataset_shape', str(args.dataset_shape), '--unet_dim', str(args.unet_dim), '--num_workers', '0',
               '--views', '36', '--train_max_batches', '1', '--val_max_batches', '1',
               '--test_max_samples', '3', '--monitor_every', '1', '--monitor_samples', '3',
               '--preview_limit', '1', '--use_tqdm']
    if args.dry_run:
        command.append('--dry_run')
    main(command)
