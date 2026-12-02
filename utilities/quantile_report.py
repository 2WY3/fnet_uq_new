"""Raw interval diagnostics; no test-time normalization or calibration."""
import csv
import json
import os

import numpy as np
from scipy.stats import rankdata


def fixed_pair_indices(length, count):
    if length < 2 or count < 1:
        raise ValueError('At least two dataset files and one monitor sample are required')
    # The original dataset repeats its last pair; do not select that index.
    return np.linspace(0, length - 2, min(count, length - 1), dtype=int).tolist()


def target_file(dataset, index):
    paths = dataset.src_path_list
    if len(paths) < 2:
        raise ValueError('A two-slice dataset needs at least two files')
    return str(paths[min(index, len(paths) - 2) + 1])


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    array = np.asarray(value).squeeze()
    if array.ndim != 2:
        raise ValueError('Diagnostics require one 2D slice at a time')
    return array


def _corr(x, y):
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def interval_statistics(lower, upper, reference, preliminary, prediction, levels=(.1, .9)):
    if not 0 < levels[0] < levels[1] < 1:
        raise ValueError('Invalid interval quantile levels')
    arrays = [_array(v) for v in (lower, upper, reference, preliminary, prediction)]
    if any(v.shape != arrays[0].shape for v in arrays):
        raise ValueError('Interval and prediction shapes must match')
    lower, upper, reference, preliminary, prediction = arrays
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError('Non-finite quantile diagnostic values')
    if np.any(upper < lower):
        raise ValueError('Crossed quantiles')
    width = upper - lower
    result = {}
    masks = {'all': np.ones(reference.shape, dtype=bool), 'body': reference > 0.096}
    for region, mask in masks.items():
        w = width[mask].astype(np.float64)
        error = np.abs(prediction - reference)[mask].astype(np.float64)
        pre_error = np.abs(preliminary - reference)[mask].astype(np.float64)
        stats = {'pixels': int(mask.sum())}
        if w.size:
            lo_error, hi_error = reference[mask] - lower[mask], reference[mask] - upper[mask]
            pinball_sum = (np.maximum(levels[0] * lo_error, (levels[0] - 1) * lo_error)
                           + np.maximum(levels[1] * hi_error, (levels[1] - 1) * hi_error))
            stats.update(
                mean_pinball_mu=float(pinball_sum.mean() / 2),
                interval_score_mu=float(2 * pinball_sum.mean() / (1 - levels[1] + levels[0])),
                picp=float(np.mean((reference[mask] >= lower[mask]) & (reference[mask] <= upper[mask]))),
                below_lower=float(np.mean(reference[mask] < lower[mask])),
                above_upper=float(np.mean(reference[mask] > upper[mask])),
                mean_width_mu=float(w.mean()), mean_width_hu=float(w.mean() * 1000 / 0.192),
                width_std_mu=float(w.std()), width_p95_mu=float(np.quantile(w, 0.95)),
                near_zero_width_fraction=float(np.mean(w <= 2e-6)),
                width_error_pearson=_corr(w, error),
                width_error_spearman=_corr(rankdata(w), rankdata(error)),
                width_pre_error_pearson=_corr(w, pre_error),
                width_pre_error_spearman=_corr(rankdata(w), rankdata(pre_error)),
            )
        result.update({region + '_' + key: value for key, value in stats.items()})
    return result


class QuantileReport:
    def __init__(self, output_dir, levels=(0.1, 0.9), preview_limit=8, display_max=0.05):
        if preview_limit < 0 or not np.isfinite(display_max) or display_max <= 0:
            raise ValueError('Invalid preview settings')
        self.output_dir = output_dir
        self.levels = levels
        self.preview_limit = preview_limit
        self.display_max = display_max
        self.rows = []
        self.saved_samples = set()
        os.makedirs(output_dir, exist_ok=True)

    def record(self, index, filename, stage, detail, reference, input_views):
        maps = {key: _array(detail[key]) for key in (
            'preliminary', 'prediction', 'lower', 'upper', 'width', 'control')}
        maps['reference'] = _array(reference)
        for key in ('raw_lower', 'raw_upper'):
            if key in detail:
                maps[key] = _array(detail[key])
                if maps[key].shape != maps['reference'].shape or not np.isfinite(maps[key]).all():
                    raise ValueError('Invalid raw quantile endpoints')
        if not np.allclose(maps['width'], maps['upper'] - maps['lower'], rtol=1e-5, atol=1e-7):
            raise ValueError('Reported width does not match the raw interval endpoints')
        row = {'sample_index': index, 'sample_file': filename, 'stage': stage,
               'input_views': input_views, 'timestep': detail['timestep'],
               'step_views': detail['views']}
        row.update(interval_statistics(maps['lower'], maps['upper'], maps['reference'],
                                       maps['preliminary'], maps['prediction'], self.levels))
        if 'raw_lower' in maps and 'raw_upper' in maps:
            if not (np.allclose(maps['lower'], np.minimum(maps['raw_lower'], maps['raw_upper']))
                    and np.allclose(maps['upper'], np.maximum(maps['raw_lower'], maps['raw_upper']))):
                raise ValueError('Repaired endpoints do not match raw endpoints')
            crossed = maps['raw_lower'] > maps['raw_upper']
            row['all_raw_crossing_fraction'] = float(crossed.mean())
            body = maps['reference'] > .096
            row['body_raw_crossing_fraction'] = float(crossed[body].mean()) if body.any() else None
            import torch
            from utilities.metrics import compute_measure
            def window(value):
                hu = (value - .192) * 1000 / .192
                return torch.from_numpy(np.clip((hu + 1000) / 3000, 0, 1)).float()
            target = window(maps['reference'])
            for name in ('preliminary', 'prediction'):
                rmse, psnr, ssim = compute_measure(window(maps[name]), target, 1)
                row.update({'all_' + name + '_window_' + key: value
                            for key, value in [('rmse', rmse), ('psnr', psnr), ('ssim', ssim)]})
        self.rows.append(row)
        if index in self.saved_samples or len(self.saved_samples) < self.preview_limit:
            self.saved_samples.add(index)
            self._save_maps(index, stage, maps)
        return row

    def record_final_state(self, index, final_state, last_prediction):
        final_state, last_prediction = _array(final_state), _array(last_prediction)
        if final_state.shape != last_prediction.shape or not np.isfinite(final_state).all():
            raise ValueError('Invalid final sampler state')
        difference = np.abs(final_state - last_prediction)
        row = next(row for row in reversed(self.rows)
                   if row['sample_index'] == index and row['stage'] == 'last_step')
        row.update(final_state_difference_mae_mu=float(difference.mean()),
                   final_state_difference_max_mu=float(difference.max()),
                   final_state_matches_prediction=float(np.allclose(final_state, last_prediction,
                                                                    rtol=1e-5, atol=1e-7)))
        if index in self.saved_samples:
            directory = os.path.join(self.output_dir, 'final_states')
            os.makedirs(directory, exist_ok=True)
            np.save(os.path.join(directory, 'case{:04d}_final_state.npy'.format(index)), final_state)
            np.save(os.path.join(directory, 'case{:04d}_difference_from_last_prediction.npy'.format(index)), difference)

    def _save_maps(self, index, stage, maps):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        stem = 'case{:04d}_{}'.format(index, stage)
        raw_dir = os.path.join(self.output_dir, 'raw', stem)
        os.makedirs(raw_dir, exist_ok=True)
        for name, value in maps.items():
            np.save(os.path.join(raw_dir, name + '.npy'), value)
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
        reference_hu = (maps['reference'] - 0.192) * 1000 / 0.192
        prediction_hu = (maps['prediction'] - 0.192) * 1000 / 0.192
        axes[0].imshow(reference_hu, cmap='gray', vmin=-1000, vmax=2000)
        axes[1].imshow(prediction_hu, cmap='gray', vmin=-1000, vmax=2000)
        plot = axes[2].imshow(maps['width'], cmap='inferno', vmin=0, vmax=self.display_max)
        fig.colorbar(plot, ax=axes[2], fraction=0.046)
        axes[3].imshow(np.abs(maps['prediction'] - maps['reference']), cmap='inferno',
                       vmin=0, vmax=self.display_max)
        for axis, title in zip(axes, ['Reference', 'Same-step reconstruction',
                                     'Uncalibrated interval width (mu)', 'Absolute error (mu)']):
            axis.set_title(title, fontsize=9)
            axis.axis('off')
        fig.suptitle(stem, fontsize=10)
        fig.text(0.5, 0.01, 'Fixed display range; raw NPY values are unchanged.', ha='center', fontsize=8)
        preview_dir = os.path.join(self.output_dir, 'previews')
        os.makedirs(preview_dir, exist_ok=True)
        fig.savefig(os.path.join(preview_dir, stem + '.png'), dpi=140, bbox_inches='tight')
        plt.close(fig)

    def finish(self, metadata=None):
        if not self.rows:
            raise ValueError('No quantile diagnostics were recorded')
        fields = list(dict.fromkeys(key for row in self.rows for key in row))
        with open(os.path.join(self.output_dir, 'quantile_diagnostics.csv'), 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
        summary = {'calibrated': False, 'nominal_interval_mass': self.levels[1] - self.levels[0],
                   'levels': list(self.levels), 'units': 'CT attenuation coefficient (mu)',
                   'display_max_mu': self.display_max,
                   'reconstruction_window': [3000, 500],
                   'interval_score_note': '2/(1-upper_q+lower_q) times endpoint pinball sum; standard interval score for equal tails',
                   'aggregation': 'mean per slice; first occurrence of each target file per stage',
                   'stages': {}, 'metadata': metadata or {}}
        for stage in sorted(set(row['stage'] for row in self.rows)):
            raw = [row for row in self.rows if row['stage'] == stage]
            unique = {}
            for row in raw:
                unique.setdefault(row['sample_file'], row)
            stats = {'raw_rows': len(raw), 'unique_targets': len(unique)}
            for key in fields:
                if not key.startswith(('all_', 'body_', 'final_state_')):
                    continue
                values = [row[key] for row in unique.values()
                          if row.get(key) is not None and np.isfinite(row[key])]
                stats[key] = float(np.mean(values)) if values else None
            summary['stages'][stage] = stats
        with open(os.path.join(self.output_dir, 'summary.json'), 'w', encoding='utf-8') as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
        return summary
