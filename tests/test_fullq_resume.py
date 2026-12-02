import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import test_quantile_uq as fixtures
from scripts.resume_qutcc_fullq import main, recovery_plan, set_flag, remove_flag, NAME
from trainers.colddiff_trainer import ColdDiffTrainer
from trainers.fullq_resume_trainer import FullQResumeTrainer
from utilities.fullq_resume import (adam_global_iteration, atomic_torch_save, capture_rng,
                                   inspect_legacy_pair, load_checkpoint, restore_rng, validate_bundle)
from utilities.quantile_uq import model_config


class ResumeStorageTests(unittest.TestCase):
    def test_interrupted_atomic_save_keeps_previous_file_and_rotates_complete_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pt'
            atomic_torch_save({'epoch': 9}, path)
            with mock.patch.object(torch, 'save', side_effect=RuntimeError('power loss')):
                with self.assertRaises(RuntimeError):
                    atomic_torch_save({'epoch': 10}, path, keep_previous=True)
            self.assertEqual(load_checkpoint(path)['epoch'], 9)
            atomic_torch_save({'epoch': 10}, path, keep_previous=True)
            self.assertEqual(load_checkpoint(path)['epoch'], 10)
            self.assertEqual(load_checkpoint(path.with_name('last.previous.pt'))['epoch'], 9)

    def test_rng_snapshot_reproduces_python_numpy_and_torch(self):
        state = capture_rng()
        a = (random.random(), float(np.random.rand()), torch.rand(3))
        restore_rng(state)
        b = (random.random(), float(np.random.rand()), torch.rand(3))
        self.assertEqual(a[0:2], b[0:2])
        torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)

    def test_legacy_inspection_uses_optimizer_epoch_not_best_filename(self):
        opt = fixtures.options(uncertainty_method='qutcc_fullq')
        cfg = model_config(opt)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['colddiff', 'colddiff_ema']:
                atomic_torch_save({'epoch': 9, 'net_param': {}, 'quantile_config': cfg},
                                  root / (NAME + '-net-' + name + '_9_epoch.pkl'))
            atomic_torch_save({'epoch': 15, 'net_param': {}, 'quantile_config': cfg},
                              root / (NAME + '-net-colddiff_best_epoch.pkl'))
            optimizer = {'epoch': 9, 'state': {1: {'step': torch.tensor(95380.)}},
                         'param_groups': [], 'scheduler': {}}
            # Saved optimizer uses a nested state_dict.
            atomic_torch_save({'epoch': 9, 'optimizer': {k: optimizer[k] for k in ['state', 'param_groups']},
                               'scheduler': {}}, root / (NAME + '-opt-colddiff_latest_epoch.pkl'))
            pair = inspect_legacy_pair(root)
            self.assertEqual(pair['next_epoch'], 10)
            self.assertEqual(pair['global_iteration'], 95380)
            self.assertIn('_9_epoch.pkl', pair['model'])
            saved = load_checkpoint(root / (NAME + '-net-colddiff_ema_9_epoch.pkl'))
            saved['epoch'] = 8
            atomic_torch_save(saved, root / (NAME + '-net-colddiff_ema_9_epoch.pkl'))
            with self.assertRaisesRegex(ValueError, 'epoch mismatch'):
                inspect_legacy_pair(root)

    def test_command_overrides_do_not_remove_boolean_neighbors(self):
        flags = ['--epochs', '40', '--use_tqdm', '--fullq_checkpoint', '--batch_size', '1']
        updated = set_flag(flags, '--epochs', 40)
        updated = remove_flag(updated, '--use_tqdm')
        self.assertIn('--fullq_checkpoint', updated)
        self.assertIn('--batch_size', updated)
        self.assertEqual(updated.count('--epochs'), 1)

    def test_dry_run_reuses_original_protocol_and_does_not_create_output(self):
        cfg = model_config(fixtures.options(uncertainty_method='qutcc_fullq'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'original', root / 'continued'
            ckpt = source / 'ckpt' / NAME
            for name in ['colddiff', 'colddiff_ema']:
                atomic_torch_save({'epoch': 9, 'net_param': {}, 'quantile_config': cfg},
                                  ckpt / (NAME + '-net-' + name + '_9_epoch.pkl'))
            atomic_torch_save({'epoch': 9, 'optimizer': {'state': {0: {'step': 95380}},
                               'param_groups': []}, 'scheduler': {}},
                              ckpt / (NAME + '-opt-colddiff_latest_epoch.pkl'))
            record = {'gpu': '1', 'command': ['python', 'colddiff_main.py', '--trainer_mode', 'train',
                      '--uncertainty_method', 'qutcc_fullq', '--dataset_path', str(root / 'train_img'),
                      '--epochs', '40', '--batch_size', '1', '--use_tqdm', '--fullq_checkpoint']}
            (source / 'commands.jsonl').write_text(json.dumps(record) + '\n', encoding='utf-8')
            transcript = io.StringIO()
            with contextlib.redirect_stdout(transcript), mock.patch('subprocess.run') as execute:
                result = main(['--source_run', str(source), '--output_dir', str(output), '--dry_run'])
            self.assertEqual(result['next_human_round'], 11)
            self.assertEqual(result['recorded_batch_size'], '1')
            self.assertEqual(result['gpu'], '1')
            self.assertIn('--fullq_checkpoint', transcript.getvalue())
            self.assertIn('--resume_opt', transcript.getvalue())
            self.assertFalse(output.exists())
            execute.assert_not_called()

    def test_corrupt_native_state_falls_back_only_to_complete_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'continued'
            ckpt = output / 'ckpt' / NAME
            state = dict(resume_version=1, net_param={}, ema_param={}, optimizer={}, scheduler={},
                         epoch=11, iter=1000, rng={}, best_val_loss=1.0, best_model={},
                         origin_record={}, quantile_config={'uncertainty_method': 'qutcc_fullq'})
            atomic_torch_save('incomplete snapshot', ckpt / 'last_training_state.pt')
            atomic_torch_save(state, ckpt / 'last_training_state.previous.pt')
            plan = recovery_plan(root / 'original', output)
            self.assertEqual(plan['completed_epoch'], 11)
            self.assertTrue(plan['bundle'].endswith('last_training_state.previous.pt'))
            self.assertEqual(len(plan['fallback_errors']), 1)
            atomic_torch_save('incomplete snapshot', ckpt / 'last_training_state.previous.pt')
            with self.assertRaisesRegex(ValueError, 'refusing silent rollback'):
                recovery_plan(root / 'original', output)


class ResumeWorkflowTests(unittest.TestCase):
    def test_legacy_pair_then_atomic_resume_keeps_ema_iter_lr_best_and_rng(self):
        original_to = torch.Tensor.to
        def cpu_to(tensor, *args, **kwargs):
            if args and str(args[0]).startswith('cuda'):
                args = ('cpu',) + args[1:]
            if str(kwargs.get('device', '')).startswith('cuda'):
                kwargs['device'] = 'cpu'
            return original_to(tensor, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data'
            data.mkdir()
            for index in range(20):
                np.save(data / ('{:04d}.npy'.format(index)), np.full((16, 16), index - 10, np.float32))
            def opts(**extra):
                defaults = dict(uncertainty_method='qutcc_fullq', dataset_path=str(data),
                                checkpoint_root=str(root / 'old/ckpt'), checkpoint_dir=NAME,
                                epochs=2, batch_size=1, num_workers=0, train_max_batches=1,
                                val_max_batches=1, start_ema_iter=0, quantile_monitor_every=0,
                                quantile_preview_limit=0, fullq_resume_bundle='', fullq_resume_ema='',
                                fullq_resume_best='', use_uncertainty_context=True, context_bank_size=8)
                return fixtures.options(**dict(defaults, **extra))
            record = {'gpu': '1', 'command': ['python', 'colddiff_main.py', '--trainer_mode', 'train',
                      '--uncertainty_method', 'qutcc_fullq', '--dataset_path', str(data),
                      '--epochs', '2', '--batch_size', '1']}
            with mock.patch.object(torch.Tensor, 'to', cpu_to), \
                    mock.patch.object(torch.nn.Module, 'cuda', lambda module: module), \
                    mock.patch.object(torch.cuda, 'set_device', lambda device: None), \
                    contextlib.redirect_stdout(io.StringIO()):
                original = ColdDiffTrainer(opts(), fixtures.SyntheticColdDiffusion(opts(), img_size=16))
                original.fit()
                original.save_opt(original.optimizer, original.scheduler, 'colddiff')
                legacy_dir = root / 'old/ckpt' / NAME
                pair = inspect_legacy_pair(legacy_dir)
                old_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in legacy_dir.glob('*.pkl')}
                ema_before = {k: v.clone() for k, v in original.ema_net.state_dict().items()}
                old_iter, old_scheduler_epoch = original.iter, original.scheduler.last_epoch
                resume_opt = opts(epochs=3, checkpoint_root=str(root / 'continued/ckpt'),
                                  net_checkpath=pair['model'], opt_checkpath=pair['optimizer'],
                                  fullq_resume_ema=pair['ema'],
                                  fullq_resume_best=str(legacy_dir / (NAME + '-net-colddiff_best_epoch.pkl')))
                continued = FullQResumeTrainer(resume_opt,
                    fixtures.SyntheticColdDiffusion(resume_opt, img_size=16), record)
                continued.fit()
                saved_path = root / 'continued/ckpt' / NAME / 'last_training_state.pt'
                saved = load_checkpoint(saved_path)
                validate_bundle(saved)
                self.assertEqual(continued.resume_iter, old_iter)
                self.assertEqual(saved['epoch'], 2)
                self.assertEqual(saved['iter'], old_iter + 2)
                self.assertEqual(continued.scheduler.last_epoch, old_scheduler_epoch + 1)
                self.assertEqual(adam_global_iteration(saved['optimizer']), saved['iter'])
                for key, value in ema_before.items():
                    torch.testing.assert_close(saved['ema_param'][key], value, rtol=0, atol=0)
                self.assertEqual(old_hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in legacy_dir.glob('*.pkl')})
                status = json.loads((saved_path.parent / 'resume_status.json').read_text())
                self.assertEqual(status['next_epoch_zero_based'], 2)
                self.assertFalse(status['rng_restored'])
                # Two independent recoveries of the same native state must take the same next step.
                final_models = []
                for branch in ['a', 'b']:
                    native_opt = opts(epochs=4, checkpoint_root=str(root / branch / 'ckpt'),
                                      fullq_resume_bundle=str(saved_path))
                    native = FullQResumeTrainer(native_opt,
                        fixtures.SyntheticColdDiffusion(native_opt, img_size=16), record)
                    native.fit()
                    final_models.append({k: v.clone() for k, v in native.net.state_dict().items()})
                    self.assertEqual(native.iter, saved['iter'] + 2)
                    self.assertEqual(native.epoch, 3)
                for key in final_models[0]:
                    torch.testing.assert_close(final_models[0][key], final_models[1][key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
