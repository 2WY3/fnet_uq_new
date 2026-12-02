import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)

# Import-only stub. Real projector calls remain forbidden in these CPU tests.
try:
    import torch_radon
except ImportError:
    stub = types.ModuleType('torch_radon')

    class UnavailableProjector:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('CPU test cannot exercise the CUDA CT projector')

    stub.Radon = stub.RadonFanbeam = UnavailableProjector
    sys.modules['torch_radon'] = stub

from colddiff_main import get_parser
from networks.colddiff import ColdDiffusion
from networks.diffunet import UnetResNetBlock
from trainers.basic_trainer import BasicTrainer
from trainers.colddiff_trainer import ColdDiffTrainer
from trainers.colddiff_tester import ColdDiffTester
from utilities.quantile_uq import (model_config, ordered_quantiles, pinball_loss,
                                   quantile_loss, validate_levels, width_to_control)
from utilities.quantile_report import (QuantileReport, fixed_pair_indices,
                                       interval_statistics, target_file)


def options(**changes):
    opt = get_parser().parse_args([])
    opt.use_uncertainty = True
    opt.uncertainty_method = 'quantile'
    opt.unet_dim = 32
    opt.dataset_shape = 16
    opt.network = 'CvG-Diff'
    opt.fnet_mode = 'off'
    for key, value in changes.items():
        setattr(opt, key, value)
    return opt


class SyntheticColdDiffusion(ColdDiffusion):
    """Only a differentiable shape/iteration fixture, not CT reconstruction."""
    def generate_sparse_and_full_ct(self, image, num_views=None, angle_bias=0):
        return image * 0.95, image


class QuantileMathTests(unittest.TestCase):
    def test_pinball_values_and_gradient_sign(self):
        prediction = torch.tensor([0., 2.], requires_grad=True)
        target = torch.ones(2)
        loss = pinball_loss(prediction, target, 0.1)
        self.assertAlmostEqual(loss.item(), 0.5, places=6)
        loss.backward()
        self.assertTrue(torch.allclose(prediction.grad, torch.tensor([-0.05, 0.45])))

    def test_true_quantiles_beat_collapsed_and_overwide_intervals(self):
        target = torch.linspace(0, 1, 10001)
        constant = lambda value: torch.full_like(target, value)
        correct = quantile_loss(constant(.1), constant(.9), target)
        self.assertLess(correct, quantile_loss(constant(.5), constant(.5), target))
        self.assertLess(correct, quantile_loss(constant(-1), constant(2), target))

    def test_ordered_width_and_control_are_separate(self):
        lower = torch.randn(4, requires_grad=True)
        raw_gap = torch.tensor([-100., -2., 0., 20.], requires_grad=True)
        lo, hi = ordered_quantiles(lower, raw_gap)
        width = hi - lo
        self.assertTrue(torch.all(hi >= lo))
        control = width_to_control(width, .02)
        self.assertFalse(control.requires_grad)
        self.assertTrue(torch.allclose(torch.exp(-control), 1 / (1 + width.detach() / .02)))
        self.assertTrue(torch.allclose(width, hi - lo))

    def test_invalid_settings(self):
        for levels in [(0, .9), (.1, 1), (.8, .9), (.1, .3), (float('nan'), .9)]:
            with self.assertRaises(ValueError):
                validate_levels(*levels)
        with self.assertRaises(ValueError):
            width_to_control(torch.ones(1), 0)
        with self.assertRaises(ValueError):
            pinball_loss(torch.ones(1), torch.ones(2), .1)


class QuantileModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3407)

    def test_unet_interfaces_and_initial_width(self):
        model = UnetResNetBlock(2, 32, resolution=16, return_uncertainty=True,
                               uncertainty_method='quantile').eval()
        image = torch.randn(1, 2, 16, 16)
        step = torch.ones(1, dtype=torch.long)
        with torch.no_grad():
            default = model(image, step)
            mean, width, lower, upper = model(image, step, return_quantiles=True)
        self.assertEqual(len(default), 2)
        self.assertEqual(tuple(mean.shape), (1, 1, 16, 16))
        self.assertTrue(torch.allclose(width, upper - lower))
        self.assertTrue(torch.allclose(width, torch.full_like(width, .02), atol=1e-6))
        self.assertTrue(torch.all(lower <= upper))
        self.assertFalse(any('conv_uncertainty' in key for key in model.state_dict()))

    def test_legacy_head_and_no_uq_interface_unchanged(self):
        for enabled in [False, True]:
            model = UnetResNetBlock(2, 32, resolution=16, return_uncertainty=enabled).eval()
            output = model(torch.zeros(1, 2, 16, 16), torch.zeros(1, dtype=torch.long))
            if enabled:
                self.assertEqual(len(output), 2)
                self.assertTrue(torch.all(output[1] >= 1e-6))
                self.assertTrue(torch.all(output[1] <= 6))
            else:
                self.assertEqual(tuple(output.shape), (1, 1, 16, 16))
            self.assertFalse(any('conv_quantile' in key for key in model.state_dict()))

    def test_two_slice_forward_loss_and_optimizer_step(self):
        opt = options(fnet_mode='lowpass', use_uncertainty_context=True,
                      use_uncertainty_warp_gate=True, context_bank_size=8)
        model = SyntheticColdDiffusion(opt, img_size=16)
        data = torch.rand(1, 2, 1, 16, 16) * .3
        target = torch.full_like(data, .2)
        prediction, flow, width, bounds = model(data, torch.tensor([6]))
        self.assertEqual(tuple(width.shape), tuple(data.shape))
        self.assertIsNotNone(flow)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        prediction.square().mean().backward(retain_graph=True)
        self.assertIsNone(model.denoise_fn.conv_quantile_lower.weight.grad)
        self.assertIsNone(model.denoise_fn.conv_quantile_gap.weight.grad)
        optimizer.zero_grad()
        loss = (prediction - target).square().mean() + quantile_loss(*bounds, target)
        loss.backward()
        self.assertGreater(model.denoise_fn.conv_quantile_lower.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.denoise_fn.conv_quantile_gap.weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(loss))
        optimizer.step()

    def test_sampling_returns_matching_step_details(self):
        model = SyntheticColdDiffusion(options(use_uncertainty_context=True), img_size=16).eval()
        data = torch.full((1, 2, 1, 16, 16), .2)
        out = model.iterative_sample(data, 1, 1, 2, return_uncertainty=True, return_details=True)
        self.assertEqual(len(out), 5)
        self.assertEqual(set(out[4]), {'direct', 'last_step'})
        self.assertEqual(out[4]['direct']['timestep'], 1)
        self.assertEqual(out[4]['last_step']['timestep'], 0)
        for detail in out[4].values():
            self.assertTrue(torch.allclose(detail['width'], detail['upper'] - detail['lower']))
            self.assertFalse(detail['width'].requires_grad)
        self.assertTrue(torch.allclose(out[0][:, 1], out[4]['last_step']['prediction']))
        plain = model.iterative_sample(data, 0, 1, 1, return_uncertainty=True)
        self.assertEqual(len(plain), 4)

    def test_legacy_and_no_uq_sampling_paths(self):
        data = torch.full((1, 2, 1, 16, 16), .2)
        for enabled in (True, False):
            opt = options(uncertainty_method='legacy', use_uncertainty=enabled)
            model = SyntheticColdDiffusion(opt, img_size=16).eval()
            out = model.iterative_sample(data, 1, 1, 1, return_uncertainty=enabled)
            self.assertEqual(len(out), 4 if enabled else 2)
            self.assertEqual(len(model(data, torch.tensor([1]))), 3 if enabled else 2)

    def test_sampling_override_rejected_for_new_scale(self):
        with self.assertRaisesRegex(ValueError, 'sampling'):
            SyntheticColdDiffusion(options(use_uncertainty_sampling=True), img_size=16)


class QuantileTrainerTests(unittest.TestCase):
    def trainer(self, quantile=True):
        trainer = ColdDiffTrainer.__new__(ColdDiffTrainer)
        trainer.use_uncertainty = True
        trainer.quantile_mode = quantile
        trainer.quantile_levels = (.1, .9)
        trainer.uncertainty_hf_cutoff = .25
        trainer.uncertainty_reg_weight = .01
        trainer.quantile_hf_weight = .05 if quantile else 0
        return trainer

    def test_trainer_uses_bounds_not_old_weighted_loss(self):
        trainer = self.trainer()
        target = torch.zeros(1, 2, 1, 16, 16)
        lo, hi = target - .1, target + .1
        actual = trainer.compute_uncertainty_loss(target, target, target + 2, (lo, hi))
        self.assertTrue(torch.allclose(actual, quantile_loss(lo, hi, target)))
        with self.assertRaises(ValueError):
            trainer.compute_uncertainty_loss(target, target, target + 2)

    def test_legacy_loss_preserved(self):
        trainer = self.trainer(False)
        target = torch.zeros(1, 2, 1, 16, 16)
        score = target + .2
        actual = trainer.compute_uncertainty_loss(target, target, score)
        self.assertAlmostEqual(actual.item(), .002, places=6)
        self.assertEqual(len(trainer.unpack_network_output((target, None, score))), 3)
        self.assertEqual(len(trainer.unpack_network_output((target, None, score, (target, target)), True)), 4)

    def test_checkpoint_roundtrip_strict_configuration(self):
        opt = options()
        model = SyntheticColdDiffusion(opt, img_size=16)
        helper = BasicTrainer()
        helper.opt, helper.net, helper.epoch = opt, model, 0
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            opt.checkpoint_root, opt.checkpoint_dir = directory, 'new'
            helper.save_model(model, 'colddiff', best_val_model=True)
            path = str(Path(directory) / 'new' / 'new-net-colddiff_best_epoch.pkl')
            loaded = helper.load_model(model, path, output=True)
            self.assertIs(loaded, model)
            opt.quantile_control_scale = .03
            with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                helper.load_model(model, path, output=True)
            opt.quantile_control_scale = .02
            legacy_path = str(Path(directory) / 'legacy.pkl')
            torch.save({'net_param': model.state_dict()}, legacy_path)
            with self.assertRaisesRegex(ValueError, 'Old score checkpoints'):
                helper.load_model(model, legacy_path, output=True)

    def test_monitor_fixed_samples_and_model_state(self):
        class Dataset:
            src_path_list = ['a.npy', 'b.npy', 'c.npy', 'd.npy']

            def __len__(self):
                return len(self.src_path_list)

            def __getitem__(self, index):
                return torch.full((2, 1, 16, 16), .2)

        trainer = self.trainer()
        trainer.opt = options(quantile_monitor_samples=2, quantile_preview_limit=0)
        trainer.net = SyntheticColdDiffusion(trainer.opt, img_size=16)
        trainer.net.train()
        trainer.net.denoise_fn.eval()
        states = [module.training for module in trainer.net.modules()]
        trainer.val_dataset, trainer.epoch = Dataset(), 0
        with tempfile.TemporaryDirectory() as directory:
            trainer.checkpoint_path = directory
            summary = trainer.monitor_quantiles()
            self.assertEqual(summary['stages']['single_step']['raw_rows'], 2)
            self.assertTrue((Path(directory) / 'quantile_monitor' / 'epoch_001' / 'summary.json').is_file())
        self.assertEqual(states, [module.training for module in trainer.net.modules()])
        self.assertTrue(all(parameter.grad is None for parameter in trainer.net.parameters()))

    def test_synthetic_cpu_training_and_test_csv_pipeline(self):
        original_to = torch.Tensor.to

        def cpu_to(tensor, *args, **kwargs):
            if args and (str(args[0]).startswith('cuda')):
                args = ('cpu',) + args[1:]
            if str(kwargs.get('device', '')).startswith('cuda'):
                kwargs['device'] = 'cpu'
            return original_to(tensor, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / 'data'
            dataset.mkdir()
            for index in range(20):
                image = np.full((16, 16), index - 10, dtype=np.float32)
                np.save(dataset / ('{:04d}.npy'.format(index)), image)
            opt = options(dataset_path=str(dataset), checkpoint_root=str(root / 'ckpt'),
                          checkpoint_dir='smoke', epochs=2, batch_size=1, num_workers=0,
                          train_max_batches=1, val_max_batches=1, start_ema_iter=0,
                          quantile_monitor_every=1, quantile_monitor_samples=1,
                          quantile_preview_limit=0, use_uncertainty_context=True)
            with mock.patch.object(torch.Tensor, 'to', cpu_to), \
                    mock.patch.object(torch.nn.Module, 'cuda', lambda module: module), \
                    mock.patch.object(torch.cuda, 'set_device', lambda device: None), \
                    contextlib.redirect_stdout(io.StringIO()):
                trainer = ColdDiffTrainer(opt, SyntheticColdDiffusion(opt, img_size=16))
                trainer.fit()
                checkpoint = root / 'ckpt' / 'smoke' / 'smoke-net-colddiff_best_epoch.pkl'
                self.assertTrue(checkpoint.is_file())
                self.assertTrue((root / 'ckpt' / 'smoke' / 'quantile_monitor' / 'epoch_002' / 'summary.json').is_file())
                opt.trainer_mode = 'test'
                opt.net_checkpath = str(checkpoint)
                opt.tester_save_path, opt.tester_save_name = str(root / 'test'), '36v'
                opt.num_views, opt.budget_ratio, opt.refine_budget = 36, 2, 4
                opt.time_back_ssim_threshold, opt.test_max_samples = .97, 3
                tester = ColdDiffTester(opt, SyntheticColdDiffusion(opt, img_size=16))
                tester.iterative_sample()
            self.assertTrue((root / 'test' / '36v' / 'CvG-Diff36_all.csv').is_file())
            summary = json.loads((root / 'test' / '36v' / 'quantile_uq' / 'summary.json').read_text())
            self.assertEqual(summary['stages']['direct']['raw_rows'], 3)
            self.assertEqual(summary['stages']['last_step']['raw_rows'], 3)
            self.assertFalse(summary['calibrated'])


class QuantileReportTests(unittest.TestCase):
    def test_fixed_pair_selection(self):
        self.assertEqual(fixed_pair_indices(526, 3), [0, 262, 524])
        self.assertNotIn(525, fixed_pair_indices(526, 32))
        dataset = types.SimpleNamespace(src_path_list=['a', 'b', 'c'])
        self.assertEqual(target_file(dataset, 1), target_file(dataset, 2))

    def test_coverage_empty_body_and_constant_width(self):
        ref = np.zeros((4, 4))
        result = interval_statistics(ref - 1, ref + 1, ref, ref, ref)
        self.assertEqual(result['all_picp'], 1)
        self.assertEqual(result['body_pixels'], 0)
        self.assertIsNone(result['all_width_error_spearman'])
        with self.assertRaisesRegex(ValueError, 'Crossed'):
            interval_statistics(ref + 1, ref - 1, ref, ref, ref)

    def test_raw_maps_preview_and_first_duplicate_summary(self):
        ref = np.full((8, 8), .2, dtype=np.float32)
        detail = {'lower': ref - .1, 'upper': ref + .1, 'preliminary': ref,
                  'prediction': ref, 'width': np.full_like(ref, .2),
                  'control': np.full_like(ref, 2), 'timestep': 6, 'views': 36}
        with tempfile.TemporaryDirectory() as directory:
            report = QuantileReport(directory, preview_limit=1)
            report.record(0, 'target.npy', 'direct', detail, ref, 36)
            bad = dict(detail, lower=ref + 1, upper=ref + 2, width=np.ones_like(ref))
            report.record(1, 'target.npy', 'direct', bad, ref, 36)
            summary = report.finish()
            stats = summary['stages']['direct']
            self.assertEqual(stats['raw_rows'], 2)
            self.assertEqual(stats['unique_targets'], 1)
            self.assertEqual(stats['body_picp'], 1)
            saved = np.load(Path(directory) / 'raw' / 'case0000_direct' / 'width.npy')
            np.testing.assert_array_equal(saved, detail['width'])
            self.assertTrue((Path(directory) / 'previews' / 'case0000_direct.png').is_file())
            self.assertFalse(json.loads((Path(directory) / 'summary.json').read_text())['calibrated'])


class QuantileRunnerTests(unittest.TestCase):
    def test_shared_protocol_and_independent_checkpoint(self):
        spec = importlib.util.spec_from_file_location('quantile_runner', ROOT / 'scripts' / 'run_quantile_uq.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = module.get_parser().parse_args(['--train_dataset_path', 'train', '--test_dataset_path', 'test', '--dry_run'])
        module.validate_args(args)
        train = module.train_command(args)
        for view in [18, 36, 72]:
            test = module.test_command(args, view)
            self.assertEqual(test[test.index('--budget_ratio') + 1], '2')
            self.assertEqual(test[test.index('--refine_budget') + 1], '4')
            self.assertNotIn('--use_uncertainty_sampling', test)
            self.assertNotIn('--use_wandb', test)
            for option in ['--quantile_lower', '--quantile_upper', '--quantile_control_scale', '--fnet_mode']:
                self.assertEqual(train[train.index(option) + 1], test[test.index(option) + 1])
        self.assertIn('fnet_uq_quantile', str(module.checkpoint_path(args)))


if __name__ == '__main__':
    unittest.main()
