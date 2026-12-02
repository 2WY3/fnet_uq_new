"""Masked reconstruction metrics following Lahiri et al. (2023), Sec. III-D."""

import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve


ROI_MIN_MU = 0.096  # HU > -500 with the project's water attenuation of 0.192.
LOG_SIZE = 15
LOG_SIGMA = 1.5
STAGES = ('direct', 'final')


def _log_kernel():
    radius = LOG_SIZE // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    radius_squared = coordinates[:, None] ** 2 + coordinates ** 2
    variance = LOG_SIGMA ** 2
    gaussian = np.exp(-radius_squared / (2 * variance))
    kernel = (radius_squared - 2 * variance) * gaussian / (variance ** 2 * gaussian.sum())
    return kernel - kernel.mean()


LOG_KERNEL = _log_kernel()


def _l2(values):
    return float(np.sqrt(np.sum(values ** 2)))


def reconstruction_quality(reference, direct, final):
    """Measure both predictions against a single raw, unwindowed mu slice."""
    reference, direct, final = map(np.asarray, (reference, direct, final))
    if reference.ndim != 2 or direct.shape != reference.shape or final.shape != reference.shape:
        raise ValueError('Reconstruction metrics require matching 2D slices')
    if not all(np.isfinite(image).all() for image in (reference, direct, final)):
        raise ValueError('Non-finite values in reconstruction metrics')

    mask = reference > ROI_MIN_MU
    masked_reference = np.where(mask, reference, 0).astype(np.float64)
    nmae_denominator = float(np.abs(masked_reference).sum())
    reference_hf = convolve(masked_reference, LOG_KERNEL, mode='constant', cval=0.0)
    nhfen_denominator = _l2(reference_hf)
    row = dict(roi_pixels=int(mask.sum()), nmae_denominator=nmae_denominator,
               nhfen_denominator=nhfen_denominator)
    for stage, prediction in zip(STAGES, (direct, final)):
        # LoG is linear: filtering the masked difference equals subtracting both filtered images.
        error = np.where(mask, prediction, 0).astype(np.float64) - masked_reference
        numerator = float(np.abs(error).sum())
        row['nmae_numerator_' + stage] = numerator
        row['nmae_' + stage] = numerator / nmae_denominator if nmae_denominator else None
        row['nhfen_' + stage] = (
            _l2(convolve(error, LOG_KERNEL, mode='constant', cval=0.0)) / nhfen_denominator
            if nhfen_denominator else None
        )
    return row


class ReconQualityReport:
    def __init__(self, output_dir, input_views):
        self.output_dir = Path(output_dir)
        self.input_views = input_views
        self.rows = []

    def record(self, index, filename, reference, direct, final):
        row = dict(sample_index=index, sample_file=str(filename))
        row.update(reconstruction_quality(reference, direct, final))
        self.rows.append(row)

    def finish(self):
        if not self.rows:
            raise ValueError('No reconstruction quality metrics were recorded')
        unique = {}
        for row in self.rows:
            unique.setdefault(row['sample_file'], row)

        summary = []
        for stage in STAGES:
            nmae_key, nhfen_key = 'nmae_' + stage, 'nhfen_' + stage
            nmae_rows = [row for row in unique.values() if row[nmae_key] is not None]
            nhfen_values = [row[nhfen_key] for row in unique.values() if row[nhfen_key] is not None]
            pooled_nmae = (
                sum(row['nmae_numerator_' + stage] for row in nmae_rows)
                / sum(row['nmae_denominator'] for row in nmae_rows) if nmae_rows else None
            )
            summary.append(dict(
                input_views=self.input_views, stage=stage,
                raw_rows=len(self.rows), unique_targets=len(unique),
                nmae=pooled_nmae, nmae_valid_slices=len(nmae_rows),
                nhfen=sum(nhfen_values) / len(nhfen_values) if nhfen_values else None,
                nhfen_valid_slices=len(nhfen_values),
            ))

        for name, rows in [('recon_quality_all.csv', self.rows), ('recon_quality_summary.csv', summary)]:
            with (self.output_dir / name).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return summary
