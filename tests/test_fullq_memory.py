import copy
import contextlib
import io
import unittest
from unittest import mock

import torch

import test_quantile_uq as fixtures
from test_fullq_uq import options, unet
from scripts import run_quantile_uq as runner
from scripts.run_qutcc_fullq import DEFAULTS
from utilities.fullq_uq import continuous_pinball_loss, cuda_report


class FullQMemoryTests(unittest.TestCase):
    def test_checkpoint_matches_training_outputs_gradients_and_rng(self):
        torch.manual_seed(3407)
        plain = unet().train()
        checked = copy.deepcopy(plain)
        checked.fullq_checkpoint = True
        image, time = torch.randn(2, 2, 16, 16), torch.tensor([2, 3])
        quantiles = torch.tensor([.2, .8])
        results = []
        for model in [plain, checked]:
            torch.manual_seed(983)
            point = model.predict_point(image, time)
            query = model.predict_quantile(image, time, quantiles)
            loss = point.square().mean() + continuous_pinball_loss(query, torch.full_like(query, .2), quantiles)
            loss.backward()
            results.append((point.detach(), query.detach(), torch.get_rng_state()))
        for a, b in zip(results[0], results[1]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for (name, a), (_, b) in zip(plain.named_parameters(), checked.named_parameters()):
            self.assertEqual(a.grad is None, b.grad is None, name)
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6, msg=name)

    def test_option_preserves_checkpoint_format_and_inference(self):
        plain = unet().eval()
        checked = copy.deepcopy(plain)
        checked.fullq_checkpoint = True
        self.assertEqual(set(plain.state_dict()), set(checked.state_dict()))
        image, time = torch.randn(1, 2, 16, 16), torch.tensor([3])
        with torch.no_grad():
            a, b = plain.fullq_prediction(image, time), checked.fullq_prediction(image, time)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_cpu_synthetic_training_epct_monitor_test_with_checkpointing(self):
        original = fixtures.options
        def memory_options(**changes):
            return original(**dict({'uncertainty_method': 'qutcc_fullq',
                                    'fullq_checkpoint': True}, **changes))
        with mock.patch.object(fixtures, 'options', side_effect=memory_options):
            fixtures.QuantileTrainerTests().test_synthetic_cpu_training_and_test_csv_pipeline()

    def test_runner_checkpoint_default_opt_out_and_cpu_diagnostics(self):
        args = runner.get_parser(DEFAULTS).parse_args([])
        self.assertIn('--fullq_checkpoint', runner.common_command(args))
        disabled = runner.get_parser(DEFAULTS).parse_args(['--no_fullq_checkpoint'])
        self.assertNotIn('--fullq_checkpoint', runner.common_command(disabled))
        with mock.patch.object(torch.cuda, 'is_available', return_value=False):
            self.assertFalse(cuda_report()['cuda_available'])


if __name__ == '__main__':
    unittest.main()
