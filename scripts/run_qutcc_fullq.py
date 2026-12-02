"""Run the independent full-backbone SQR experiment, without calibration."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_quantile_uq import main as run


DEFAULTS = dict(uncertainty_method='qutcc_fullq',
                output_dir=str(ROOT / 'qutcc_fullq_output'),
                quantile_lower=.1, quantile_upper=.9, quantile_hf_weight=.05,
                fullq_checkpoint=True)


def main(argv=None):
    return run(argv, defaults=DEFAULTS)


if __name__ == '__main__':
    main()
