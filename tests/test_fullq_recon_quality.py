import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.signal import convolve2d

import test_quantile_uq as fixtures
from scripts import run_quantile_uq as runner
from scripts.run_qutcc_fullq import DEFAULTS, main as run_fullq
from trainers.colddiff_tester import ColdDiffTester
from utilities.quantile_uq import model_config
from utilities.recon_quality import LOG_KERNEL, ReconQualityReport, reconstruction_quality


class ReconQualityTests(unittest.TestCase):
    def test_identical_image_and_known_intensity_scaling(self):
        reference = np.full((24, 24), 0.2)
        reference[4:10, 8:12] = 0.3
        result = reconstruction_quality(reference, reference, reference * 1.25)
        for metric in ('nmae', 'nhfen'):
            self.assertEqual(result[metric + '_direct'], 0.0)
            self.assertAlmostEqual(result[metric + '_final'], 0.25)

    def test_log_detects_local_detail_and_uses_mask_before_filter(self):
        reference = np.full((24, 24), 0.03)
        reference[5:18, 5:18] = 0.2
        reference[10:14, 11:14] = 0.3
        changed_background = np.where(reference > 0.096, reference, 7.0)
        changed_detail = changed_background.copy()
        changed_detail[6, 5] += 0.05

        result = reconstruction_quality(reference, changed_background, changed_detail)
        self.assertEqual(LOG_KERNEL.shape, (15, 15))
        self.assertAlmostEqual(LOG_KERNEL.sum(), 0)
        self.assertEqual(result['nhfen_direct'], 0)
        self.assertEqual(result['nmae_direct'], 0)
        self.assertGreater(result['nhfen_final'], 0)
        mask = reference > 0.096
        base = convolve2d(mask * reference, LOG_KERNEL, mode='same')
        predicted = convolve2d(mask * changed_detail, LOG_KERNEL, mode='same')
        expected = np.linalg.norm(predicted - base) / np.linalg.norm(base)
        self.assertAlmostEqual(result['nhfen_final'], expected, places=12)

    def test_threshold_is_strict_and_empty_roi_stays_blank(self):
        reference = np.full((16, 16), 0.096, dtype=np.float32)
        result = reconstruction_quality(reference, reference, reference + 1)
        self.assertEqual(result['roi_pixels'], 0)
        for stage in ('direct', 'final'):
            self.assertIsNone(result['nmae_' + stage])
            self.assertIsNone(result['nhfen_' + stage])

    def test_zero_high_frequency_denominator_does_not_invalidate_nmae(self):
        reference = np.full((16, 16), 0.2)
        with patch('utilities.recon_quality.convolve', return_value=np.zeros_like(reference)):
            result = reconstruction_quality(reference, reference, reference * 2)
        self.assertAlmostEqual(result['nmae_final'], 1.0)
        self.assertEqual(result['nhfen_denominator'], 0.0)
        self.assertIsNone(result['nhfen_final'])

    def test_pool_nmae_but_average_nhfen_skip_duplicate_and_empty(self):
        a = np.full((16, 16), 0.2)
        b = np.full((16, 16), 0.4)
        empty = np.zeros_like(a)
        with tempfile.TemporaryDirectory() as directory:
            report = ReconQualityReport(directory, 36)
            report.record(0, 'a.npy', a, a, a * 2)
            report.record(1, 'b.npy', b, b, b)
            report.record(2, 'b.npy', b, b, b * 9)
            report.record(3, 'empty.npy', empty, empty, empty)
            direct, final = report.finish()
            self.assertEqual(final['input_views'], 36)
            self.assertEqual(final['raw_rows'], 4)
            self.assertEqual(final['unique_targets'], 3)
            self.assertEqual(final['nmae_valid_slices'], 2)
            self.assertEqual(final['nhfen_valid_slices'], 2)
            self.assertEqual(direct['nmae'], 0)
            self.assertAlmostEqual(final['nmae'], 1 / 3)
            self.assertAlmostEqual(final['nhfen'], 1 / 2)
            with (Path(directory) / 'recon_quality_all.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[-1]['nhfen_final'], '')
            self.assertEqual(rows[-1]['nmae_final'], '')
            with (Path(directory) / 'recon_quality_summary.csv').open(newline='', encoding='utf-8') as stream:
                self.assertEqual([row['stage'] for row in csv.DictReader(stream)], ['direct', 'final'])

    def test_invalid_shape_and_nonfinite(self):
        a = np.ones((4, 4))
        with self.assertRaisesRegex(ValueError, 'matching 2D'):
            reconstruction_quality(a, a, a[:, :2])
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            reconstruction_quality(a, a, a * np.nan)


class FullQReconQualityTests(unittest.TestCase):
    def test_runner_forwards_flag_only_to_test(self):
        parser = runner.get_parser(DEFAULTS)
        argv = ['--train_dataset_path', 'train', '--test_dataset_path', 'test', '--dry_run']
        args = parser.parse_args(argv)
        self.assertNotIn('--recon_quality_metrics', runner.test_command(args, 36))
        args = parser.parse_args(argv + ['--recon_quality_metrics'])
        runner.validate_args(args)
        child = runner.test_command(args, 36)
        self.assertEqual(child.count('--recon_quality_metrics'), 1)
        self.assertIn('qutcc_fullq', child)
        self.assertNotIn('--use_uncertainty_sampling', child)
        self.assertNotIn('--recon_quality_metrics', runner.train_command(args))
        args.stage = 'train'
        with self.assertRaisesRegex(ValueError, 'requires --stage test or both'):
            runner.validate_args(args)

    def test_runner_checks_all_requested_views_before_running(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / 'test' / 'test_72v'
            existing.mkdir(parents=True)
            (existing / 'CvG-Diff72_stat.csv').touch()
            error = io.StringIO()
            with patch.object(runner, 'execute') as execute, contextlib.redirect_stderr(error):
                with self.assertRaises(SystemExit):
                    run_fullq(['--stage', 'test', '--views', '18', '72',
                               '--test_dataset_path', directory, '--output_dir', directory,
                               '--recon_quality_metrics'])
            self.assertIn('Test results already exist', error.getvalue())
            execute.assert_not_called()

    def test_tester_uses_actual_final_state_and_keeps_existing_reports(self):
        original_to = torch.Tensor.to

        def cpu_to(tensor, device, *args, **kwargs):
            return original_to(tensor, 'cpu' if str(device) == 'cuda' else device, *args, **kwargs)

        # The fake sampler's last network prediction differs from its final output.
        def fake_sample(sparse, timestep, *args, **kwargs):
            reference = sparse / .95
            direct = reference * 1.25
            last_prediction = reference * 1.125
            final = reference * 1.5

            def details(prediction):
                point = prediction[:, 1]
                width = torch.full_like(point, .02)
                return {'preliminary': point, 'prediction': point, 'lower': point - width / 2,
                        'upper': point + width / 2, 'width': width, 'control': torch.log1p(width / .02),
                        'timestep': timestep, 'views': 36}

            width_seq = torch.full_like(sparse, .02)
            return final, direct, width_seq, width_seq, {
                'direct': details(direct), 'last_step': details(last_prediction)}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'dataset'
            data.mkdir()
            for index in range(3):
                image = np.arange(256, dtype=np.float32).reshape(16, 16) + index * 20
                np.save(data / ('{:04d}.npy'.format(index)), image)
            opt = fixtures.options(uncertainty_method='qutcc_fullq', recon_quality_metrics=True,
                                   trainer_mode='test', dataset_path=str(data), num_views=36,
                                   num_workers=0, budget_ratio=2, refine_budget=4,
                                   time_back_ssim_threshold=.97, quantile_preview_limit=0,
                                   tester_save_path=str(root / 'test'), tester_save_name='test_36v')
            net = fixtures.SyntheticColdDiffusion(opt, img_size=16)
            checkpoint = root / 'checkpoint.pkl'
            torch.save({'net_param': net.state_dict(), 'quantile_config': model_config(opt)}, checkpoint)
            opt.net_checkpath = str(checkpoint)
            with patch.object(net, 'iterative_sample', side_effect=fake_sample), \
                    patch.object(torch.nn.Module, 'cuda', lambda module: module), \
                    patch.object(torch.Tensor, 'to', cpu_to), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                ColdDiffTester(opt, net).iterative_sample()
            out = root / 'test' / 'test_36v'
            with (out / 'recon_quality_summary.csv').open(newline='', encoding='utf-8') as stream:
                direct, final = tuple(csv.DictReader(stream))
            self.assertEqual((direct['stage'], final['stage']), ('direct', 'final'))
            for row, expected in ((direct, .25), (final, .5)):
                for key, value in [('raw_rows', '3'), ('unique_targets', '2'),
                                   ('nmae_valid_slices', '2'), ('nhfen_valid_slices', '2')]:
                    self.assertEqual(row[key], value)
                self.assertAlmostEqual(float(row['nmae']), expected, places=6)
                self.assertAlmostEqual(float(row['nhfen']), expected, places=6)
            with (out / 'recon_quality_all.csv').open(newline='', encoding='utf-8') as stream:
                detail = list(csv.DictReader(stream))
            self.assertEqual(len(detail), 3)
            self.assertEqual(detail[1]['sample_file'], detail[2]['sample_file'])
            self.assertTrue((out / 'CvG-Diff36_stat.csv').is_file())
            uq_path = out / 'quantile_uq'
            summary = json.loads((uq_path / 'summary.json').read_text())
            self.assertEqual(summary['stages']['last_step']['final_state_matches_prediction'], 0)
            self.assertFalse((uq_path / 'raw').exists())
            with self.assertRaisesRegex(FileExistsError, 'Test results already exist'):
                ColdDiffTester(opt, net)


if __name__ == '__main__':
    unittest.main()
