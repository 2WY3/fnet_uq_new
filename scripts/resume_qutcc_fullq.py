"""Recover a matched old checkpoint triplet or a complete atomic training state."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utilities.fullq_resume import inspect_legacy_pair, load_checkpoint, validate_bundle

NAME = 'fnet_uq_qutcc_fullq'


def get_value(command, flag, default=None):
    return command[command.index(flag) + 1] if flag in command else default


def set_flag(command, flag, value=None):
    result = list(command)
    while flag in result:
        index = result.index(flag)
        del result[index]
        if index < len(result) and not result[index].startswith('--'):
            del result[index]
    result.append(flag)
    if value is not None:
        result.append(str(value))
    return result


def remove_flag(command, flag):
    result = set_flag(command, flag)
    result.remove(flag)
    return result


def origin_record(source):
    path = source / 'commands.jsonl'
    if not path.is_file():
        raise ValueError('Missing original commands.jsonl: ' + str(path))
    records = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    selected = [record for record in records
                if get_value(record['command'], '--trainer_mode') == 'train'
                and get_value(record['command'], '--uncertainty_method') == 'qutcc_fullq']
    if not selected:
        raise ValueError('No recorded full-q training command found')
    return selected[-1]


def recovery_plan(source, output):
    if source == output:
        raise ValueError('Use a separate output directory to protect the original run')
    for root in [output, source]:
        directory = root / 'ckpt' / NAME
        candidates = [directory / 'last_training_state.pt', directory / 'last_training_state.previous.pt']
        found = [path for path in candidates if path.is_file()]
        errors = []
        for path in found:
            try:
                state = load_checkpoint(path)
                validate_bundle(state)
                return {'kind': 'bundle', 'bundle': str(path), 'completed_epoch': int(state['epoch']),
                        'global_iteration': int(state['iter']), 'origin': state['origin_record'],
                        'rng_saved': True, 'fallback_errors': errors}
            except Exception as error:
                errors.append('{}: {}'.format(path, error))
        if found:
            raise ValueError('No valid atomic state; refusing silent rollback to an older experiment: ' + '; '.join(errors))
    pair = inspect_legacy_pair(source / 'ckpt' / NAME)
    pair.update(kind='legacy', origin=origin_record(source), rng_saved=False)
    best = source / 'ckpt' / NAME / (NAME + '-net-colddiff_best_epoch.pkl')
    pair['best'] = str(best) if best.is_file() else ''
    return pair


def execute(command, output, gpu):
    print('CUDA_VISIBLE_DEVICES={} {}'.format(gpu, ' '.join(shlex.quote(str(s)) for s in command)), flush=True)
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = str(gpu)
    start = time.perf_counter()
    result = subprocess.run(command, cwd=str(ROOT), env=environment)
    record = {'time': datetime.datetime.now().isoformat(), 'command': command,
              'gpu': gpu, 'returncode': result.returncode, 'elapsed_seconds': time.perf_counter() - start}
    with (output / 'resume_execution.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record) + '\n')
    result.check_returncode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_run', default=str(ROOT / 'qutcc_fullq_output'))
    parser.add_argument('--output_dir', default=str(ROOT / 'qutcc_fullq_resume'))
    parser.add_argument('--epochs', type=int, default=None, help='total target epochs, not extra epochs')
    parser.add_argument('--gpu', default=None, help='defaults to the original recorded visible device')
    parser.add_argument('--stage', choices=['train', 'both'], default='both')
    parser.add_argument('--test_dataset_path', default='')
    parser.add_argument('--views', type=int, nargs='+', choices=[18, 36, 72], default=[18, 36, 72])
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args(argv)
    try:
        source, output = Path(args.source_run).resolve(), Path(args.output_dir).resolve()
        plan = recovery_plan(source, output)
        record = plan['origin']
        original = record['command'][2:]
        epochs = args.epochs if args.epochs is not None else int(get_value(original, '--epochs', 40))
        next_epoch = plan['completed_epoch'] + 1
        if epochs < next_epoch:
            raise ValueError('Target epochs are below completed rounds ({})'.format(next_epoch))
        gpu = args.gpu if args.gpu is not None else record.get('gpu', '0')
        test_data = args.test_dataset_path or str(Path(get_value(original, '--dataset_path')).with_name('test_img'))
        if args.stage == 'both' and not Path(test_data).is_dir() and not args.dry_run:
            raise ValueError('Test dataset not found: ' + test_data)
        command = list(original)
        replacements = {'--epochs': epochs, '--checkpoint_root': str(output / 'ckpt'),
                        '--checkpoint_dir': NAME, '--run_name': NAME + '_resume',
                        '--fullq_resume_origin_record': str(output / 'resume_origin.json')}
        if plan['kind'] == 'bundle':
            replacements['--fullq_resume_bundle'] = plan['bundle']
        else:
            replacements.update({'--net_checkpath': plan['model'], '--opt_checkpath': plan['optimizer'],
                                 '--fullq_resume_ema': plan['ema'], '--fullq_resume_best': plan['best']})
        for flag, value in replacements.items():
            if value != '':
                command = set_flag(command, flag, value)
        command = set_flag(set_flag(command, '--resume'), '--resume_opt')
        summary = {key: value for key, value in plan.items() if key != 'origin'}
        summary.update(next_epoch_zero_based=next_epoch, next_human_round=next_epoch + 1,
                       target_total_epochs=epochs, output=str(output), gpu=gpu,
                       recorded_batch_size=get_value(original, '--batch_size'),
                       recorded_dataset_path=get_value(original, '--dataset_path'))
        print(json.dumps(summary, indent=2), flush=True)
        training = [sys.executable, str(ROOT / 'scripts' / 'continue_fullq_main.py')] + command
        if args.dry_run:
            print(' '.join(shlex.quote(str(s)) for s in training))
            return summary
        output.mkdir(parents=True, exist_ok=True)
        (output / 'resume_origin.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        (output / 'resume_plan.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        if epochs > next_epoch:
            execute(training, output, gpu)
        else:
            print('[Resume] Training target already completed; skipping training.', flush=True)
        if args.stage == 'both':
            for view in args.views:
                test = remove_flag(remove_flag(original, '--resume'), '--resume_opt')
                for flag, value in {'--trainer_mode': 'test', '--split': 'test', '--dataset_path': test_data,
                                    '--num_views': view, '--net_checkpath': str(output / 'ckpt' / NAME / (NAME + '-net-colddiff_best_epoch.pkl')),
                                    '--tester_save_path': str(output / 'test'), '--tester_save_name': 'test_{}v'.format(view),
                                    '--budget_ratio': 2, '--refine_budget': 4,
                                    '--time_back_ssim_threshold': .97, '--test_max_samples': 0}.items():
                    test = set_flag(test, flag, value)
                execute([sys.executable, str(ROOT / 'colddiff_main.py')] + test, output, gpu)
        return summary
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
