import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

# Reuse the explicit fake CT projector, never a substitute for real CUDA physics.
import test_quantile_uq as fixtures
from networks.diffunet import ResnetBlock, UnetResNetBlock
from trainers.basic_trainer import BasicTrainer
from trainers.colddiff_trainer import ColdDiffTrainer
from utilities.fullq_uq import (continuous_pinball_loss, deterministic_endpoints,
                                 quantile_vector, repair_endpoints, validate_epsilon)
from utilities.quantile_report import QuantileReport
from scripts import run_quantile_uq as runner
from scripts.run_qutcc_fullq import DEFAULTS


def options(**changes):
    return fixtures.options(**dict({'uncertainty_method': 'qutcc_fullq'}, **changes))


def unet():
    return UnetResNetBlock(2, 32, resolution=16, return_uncertainty=True,
                          uncertainty_method='qutcc_fullq')


class FullQMathTests(unittest.TestCase):
    def test_per_slice_pinball_and_gradient(self):
        pred = torch.tensor([[[[[0.]]], [[[2.]]]]], requires_grad=True)
        target = torch.ones_like(pred)
        q = torch.tensor([[.1, .9]])
        loss = continuous_pinball_loss(pred, target, q)
        self.assertAlmostEqual(loss.item(), .1, places=6)
        loss.backward()
        torch.testing.assert_close(pred.grad.flatten(), torch.tensor([-.05, .05]))
        with self.assertRaises(ValueError):
            continuous_pinball_loss(pred, target, torch.ones(2) * .2)
        for bad in [0, 1, float('nan')]:
            with self.assertRaises(ValueError):
                continuous_pinball_loss(pred, target, bad)

    def test_endpoint_repair_and_validation(self):
        lo, hi = repair_endpoints(torch.tensor([2., 0.]), torch.tensor([1., 3.]))
        torch.testing.assert_close(lo, torch.tensor([1., 0.]))
        torch.testing.assert_close(hi, torch.tensor([2., 3.]))
        for bad in [0, .5, float('nan')]:
            with self.assertRaises(ValueError):
                validate_epsilon(bad)
        with self.assertRaises(ValueError):
            quantile_vector(torch.ones(2, 1) * .5, 2, torch.ones(2))

    def test_endpoint_context_restores_mixed_states_after_error(self):
        model = unet().train()
        model.qemb.eval()
        states = [m.training for m in model.modules()]
        with self.assertRaisesRegex(RuntimeError, 'probe'):
            with deterministic_endpoints(model):
                self.assertFalse(torch.is_grad_enabled())
                self.assertTrue(all(not m.training for m in model.modules()))
                raise RuntimeError('probe')
        self.assertEqual(states, [m.training for m in model.modules()])
        self.assertTrue(torch.is_grad_enabled())


class FullQBackboneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3407)

    def test_every_residual_block_receives_centered_q_and_independent_t(self):
        model = unet().eval()
        image, t = torch.randn(1, 2, 16, 16), torch.tensor([2])
        blocks = {name: m for name, m in model.named_modules() if isinstance(m, ResnetBlock)}
        seen = {}
        hooks = [module.register_forward_pre_hook(
            lambda m, args, name=name: seen.setdefault(name, []).append(args[1].detach().clone()))
            for name, module in blocks.items()]
        try:
            with torch.no_grad():
                model.predict_point(image, t)
                model.predict_quantile(image, t, .5)
                model.predict_quantile(image, t, .1)
                model.predict_quantile(image, t, .9)
                model.predict_quantile(image, t + 1, .1)
            self.assertEqual(set(seen), set(blocks))
            self.assertTrue(any(k.startswith('down.') for k in seen))
            self.assertTrue(any(k.startswith('mid.') for k in seen))
            self.assertTrue(any(k.startswith('up.') for k in seen))
            for calls in seen.values():
                self.assertEqual(len(calls), 5)
                torch.testing.assert_close(calls[0], calls[1], rtol=0, atol=0)
                self.assertFalse(torch.equal(calls[2], calls[3]))
                self.assertFalse(torch.equal(calls[2], calls[4]))
        finally:
            for hook in hooks:
                hook.remove()

    def test_point_has_no_q_embedding_path_and_random_q_updates_backbone(self):
        model = unet().eval()
        image, t = torch.randn(2, 2, 16, 16), torch.tensor([1, 3])
        point = model.predict_point(image, t)
        point.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in model.qemb.parameters()))
        model.zero_grad(set_to_none=True)
        query = model.predict_quantile(image, t, torch.tensor([.2, .8]))
        continuous_pinball_loss(query, torch.full_like(query, .2), torch.tensor([.2, .8])).backward()
        self.assertGreater(model.qemb[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.conv_quantile.weight.grad.abs().sum().item(), 0)
        for name in ['down.0.block.0', 'mid.block_1', 'up.0.block.0']:
            block = dict(model.named_modules())[name]
            self.assertGreater(block.temb_proj.weight.grad.abs().sum().item(), 0)

    def test_deterministic_gate_endpoints_and_dropout_rng_preserved(self):
        model = unet().train()
        image, t = torch.randn(1, 2, 16, 16), torch.tensor([1])
        state = torch.get_rng_state()
        first = model.fullq_prediction(image, t)
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        point = model.predict_point(image, t)
        torch.testing.assert_close(first[0], point)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        second = model.fullq_prediction(image, t)
        for index in [1, 2, 3, 4, 5]:
            self.assertFalse(first[index].requires_grad)
            torch.testing.assert_close(first[index], second[index], rtol=0, atol=0)
        self.assertTrue(model.training)
        self.assertTrue(torch.all(first[2] <= first[3]))

    def test_four_training_queries_per_slice_and_sqr_loss_payload(self):
        opt = options(fnet_mode='lowpass', use_uncertainty_context=True,
                      use_uncertainty_warp_gate=True, context_bank_size=8)
        model = fixtures.SyntheticColdDiffusion(opt, img_size=16).train()
        data, t = torch.rand(2, 2, 1, 16, 16) * .3, torch.tensor([3, 3])
        calls = []
        hook = model.denoise_fn.conv_in.register_forward_hook(lambda *args: calls.append(1))
        prediction, flow, width, payload = model(data, t)
        hook.remove()
        self.assertEqual(len(calls), 8)
        self.assertEqual(tuple(payload['levels'].shape), (2, 2))
        self.assertTrue(torch.all(payload['levels'] >= opt.fullq_epsilon))
        self.assertTrue(torch.all(payload['levels'] < 1 - opt.fullq_epsilon))
        self.assertEqual(torch.unique(payload['levels']).numel(), 4)
        self.assertIsNotNone(flow)
        self.assertFalse(width.requires_grad)
        prediction.square().mean().backward(retain_graph=True)
        self.assertIsNone(model.denoise_fn.conv_quantile.weight.grad)
        self.assertTrue(all(p.grad is None for p in model.denoise_fn.qemb.parameters()))
        model.zero_grad(set_to_none=True)
        trainer = fixtures.QuantileTrainerTests().trainer()
        trainer.fullq_mode = True
        target = torch.full_like(prediction, .2)
        loss = trainer.compute_uncertainty_loss(prediction, target, width, payload)
        loss.backward()
        self.assertGreater(model.denoise_fn.conv_quantile.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.denoise_fn.qemb[-1].weight.grad.abs().sum().item(), 0)

    def test_frozen_teacher_and_inference_skip_random_training_query(self):
        model = fixtures.SyntheticColdDiffusion(options(), img_size=16).train().requires_grad_(False)
        calls = []
        hook = model.denoise_fn.conv_in.register_forward_hook(lambda *args: calls.append(1))
        output = model(torch.full((1, 2, 1, 16, 16), .2), torch.tensor([1]))
        hook.remove()
        self.assertEqual(len(calls), 6)
        self.assertIsNone(output[3])
        model.eval()
        out = model.iterative_sample(torch.full((1, 2, 1, 16, 16), .2), 1, 1, 2,
                                     return_uncertainty=True, return_details=True)
        for detail in out[4].values():
            torch.testing.assert_close(detail['lower'], torch.minimum(detail['raw_lower'], detail['raw_upper']))
            torch.testing.assert_close(detail['width'], detail['upper'] - detail['lower'])
        self.assertEqual(out[4]['direct']['timestep'], 1)
        self.assertEqual(out[4]['last_step']['timestep'], 0)

    def test_width_drives_existing_refinement_and_prior_gate(self):
        model = fixtures.SyntheticColdDiffusion(options(
            fnet_mode='lowpass', use_uncertainty_context=True,
            use_uncertainty_warp_gate=True, context_bank_size=8), img_size=16).eval()
        data, t = torch.rand(1, 2, 1, 16, 16) * .3, torch.tensor([2])
        def endpoint(scale):
            return lambda x, t, q: torch.full_like(x[:, :1], float(q) * scale)
        with torch.no_grad(), mock.patch.object(model.denoise_fn, 'predict_quantile', side_effect=endpoint(.01)):
            small = model.predict_pair(data[:, 0], data[:, 1], t, return_details=True)
        with torch.no_grad(), mock.patch.object(model.denoise_fn, 'predict_quantile', side_effect=endpoint(.1)):
            large = model.predict_pair(data[:, 0], data[:, 1], t, return_details=True)
        self.assertFalse(torch.allclose(small[1], large[1]))
        self.assertGreater(large[5]['current']['control'].mean(), small[5]['current']['control'].mean())


class FullQWorkflowTests(unittest.TestCase):
    def test_checkpoint_roundtrip_rejects_fixed_and_lightweight_configs(self):
        opt = options()
        model = fixtures.SyntheticColdDiffusion(opt, img_size=16)
        helper = BasicTrainer()
        helper.opt, helper.net, helper.epoch = opt, model, 0
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            opt.checkpoint_root, opt.checkpoint_dir = directory, 'fullq'
            helper.save_model(model, 'colddiff', best_val_model=True)
            path = str(Path(directory) / 'fullq' / 'fullq-net-colddiff_best_epoch.pkl')
            self.assertIs(helper.load_model(model, path, output=True), model)
            for wrong in ['quantile', 'qutcc']:
                saved = torch.load(path)
                saved['quantile_config']['uncertainty_method'] = wrong
                bad = str(Path(directory) / (wrong + '.pkl'))
                torch.save(saved, bad)
                with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                    helper.load_model(model, bad, output=True)

    def test_raw_repaired_maps_scores_and_final_state_separation(self):
        ref = np.full((16, 16), .2, dtype=np.float32)
        detail = dict(preliminary=ref, prediction=ref, raw_lower=ref + .1, raw_upper=ref - .1,
                      lower=ref - .1, upper=ref + .1, width=np.full_like(ref, .2),
                      control=np.full_like(ref, np.log(11)), timestep=0, views=288)
        with tempfile.TemporaryDirectory() as directory:
            report = QuantileReport(directory, preview_limit=1)
            row = report.record(0, 'target', 'last_step', detail, ref, 36)
            report.record_final_state(0, ref + .02, ref)
            summary = report.finish()
            self.assertEqual(row['body_raw_crossing_fraction'], 1)
            self.assertAlmostEqual(row['body_mean_pinball_mu'], .01, places=6)
            self.assertAlmostEqual(row['body_interval_score_mu'], .2, places=6)
            self.assertEqual(row['final_state_matches_prediction'], 0)
            root = Path(directory)
            np.testing.assert_array_equal(np.load(root / 'raw/case0000_last_step/raw_lower.npy'), detail['raw_lower'])
            self.assertTrue((root / 'final_states/case0000_final_state.npy').is_file())
            self.assertFalse(summary['calibrated'])

    def test_fullq_monitor_restores_state_without_gradients(self):
        original_options = fixtures.options
        def full_options(**changes):
            return original_options(**dict({'uncertainty_method': 'qutcc_fullq'}, **changes))
        with mock.patch.object(fixtures, 'options', side_effect=full_options):
            fixtures.QuantileTrainerTests().test_monitor_fixed_samples_and_model_state()

    def test_two_epoch_synthetic_cpu_pipeline_including_epct(self):
        original_options = fixtures.options
        def full_options(**changes):
            return original_options(**dict({'uncertainty_method': 'qutcc_fullq'}, **changes))
        with mock.patch.object(fixtures, 'options', side_effect=full_options):
            fixtures.QuantileTrainerTests().test_synthetic_cpu_training_and_test_csv_pipeline()

    def test_runner_protocol_and_refuses_weight_overwrite(self):
        args = runner.get_parser(DEFAULTS).parse_args([
            '--train_dataset_path', 'train', '--test_dataset_path', 'test', '--dry_run'])
        runner.validate_args(args)
        self.assertEqual(args.uncertainty_method, 'qutcc_fullq')
        self.assertEqual((args.quantile_lower, args.quantile_upper, args.quantile_hf_weight), (.1, .9, .05))
        train = runner.train_command(args)
        self.assertIn('fnet_uq_qutcc_fullq', str(runner.checkpoint_path(args)))
        for view in [18, 36, 72]:
            test = runner.test_command(args, view)
            self.assertEqual(test[test.index('--budget_ratio') + 1], '2')
            self.assertEqual(test[test.index('--refine_budget') + 1], '4')
            self.assertEqual(test[test.index('--time_back_ssim_threshold') + 1], '0.97')
            for key in ['--fnet_mode', '--quantile_loss_weight', '--quantile_hf_weight', '--fullq_epsilon']:
                self.assertEqual(train[train.index(key) + 1], test[test.index(key) + 1])
            self.assertNotIn('--use_wandb', test)
            self.assertNotIn('--use_uncertainty_sampling', test)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ckpt = root / 'ckpt/fnet_uq_qutcc_fullq'
            ckpt.mkdir(parents=True)
            (ckpt / 'old.pkl').touch()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit), \
                    mock.patch.object(runner, 'execute') as execute:
                runner.main(['--train_dataset_path', directory, '--test_dataset_path', directory,
                             '--output_dir', directory], defaults=DEFAULTS)
            execute.assert_not_called()


if __name__ == '__main__':
    unittest.main()
