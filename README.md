# FullQ: Continuous Quantile UQ for Sparse-View CT Reconstruction

This project extends [CvG-Diff](https://github.com/xmed-lab/CvG-Diff) with low-pass FNet alignment and a full-backbone quantile-conditioned U-Net. The point reconstruction remains time-conditioned; the quantile branch uses both the degradation timestep and the requested quantile. Training samples continuous quantile levels and uses pinball loss. The width of the predicted 0.1 to 0.9 interval conditions prior fusion and high-frequency refinement.

The interval is **not conformally calibrated**. Its nominal level is 80%, not a coverage guarantee. This repository does not distribute CT data, model weights, or experiment outputs.

## Setup

Use Linux with a compatible PyTorch/CUDA installation and the CUDA build toolchain for torch-radon. From the repository root:

```bash
python -m pip install -r requirements-quantile-server.txt
# Skip this if torch_radon already imports in the selected environment.
python -m pip install --no-build-isolation ./torch-radon
python -c "import torch, torch_radon; print(torch.__version__, torch.cuda.is_available())"
```

The vendored torch-radon source already includes the FFT compatibility change; the original patch is included for reference. The separate `requirements.txt` is the original CvG-Diff environment reference. The commands below do not require Weights & Biases. Restore or prepare your own AAPM dataset as separate directories of slice `.npy` files; see `datasets/preprocess_aapm.py` for the original preprocessing helper.

## Train and Test

Run from the repository root. Set paths to the local training and test data and use an output directory reserved for this run:

```bash
TRAIN=/path/to/aapm16/train_img
TEST=/path/to/aapm16/test_img
OUT="$PWD/qutcc_fullq_output"

python scripts/run_qutcc_fullq.py --stage both \
  --train_dataset_path "$TRAIN" --test_dataset_path "$TEST" \
  --output_dir "$OUT" --views 18 36 72 \
  --epochs 40 --batch_size 2 --gpu 0 --num_workers 0 --use_tqdm
```

Use `--stage train` for training only. Add `--dry_run` to print commands without starting an experiment. Batch size 2 is the runner default, not a guarantee that full-size training fits on your GPU; record any protocol change.

To evaluate an existing FullQ checkpoint and include NMAE and NHFEN:

```bash
CKPT="$OUT/ckpt/fnet_uq_qutcc_fullq/fnet_uq_qutcc_fullq-net-colddiff_best_epoch.pkl"
EVAL="$PWD/qutcc_fullq_eval_$(date +%Y%m%d_%H%M%S)"
python scripts/run_qutcc_fullq.py --stage test --checkpoint "$CKPT" \
  --test_dataset_path "$TEST" --output_dir "$EVAL" --views 18 36 72 \
  --gpu 0 --num_workers 0 --recon_quality_metrics
```

Under each `test/test_<views>v/`, standard reconstruction statistics and quantile diagnostics are saved separately. The optional NMAE/NHFEN summary is `recon_quality_summary.csv`; use the `final` row for the final reconstruction, not the `direct` row. The optional metrics use the unwindowed reference ROI (HU > -500) and keep the first row for each distinct target file. Existing fixed two-head and lightweight quantile weights must not be used as FullQ checkpoints.

## Resume

Keep the original run directory, including `commands.jsonl` and checkpoint state. Resume into a separate output directory; `--epochs` is the total target, not the number of additional epochs. Add `--dry_run` first to inspect the selected recovery state.

```bash
python scripts/resume_qutcc_fullq.py --stage train --source_run "$OUT" \
  --output_dir "$PWD/qutcc_fullq_resume" --epochs 40 --gpu 0
```

## Tests and Credits

```bash
python -m unittest discover -s tests -v
```

The CPU pipeline tests use a synthetic projector; they do not validate the CUDA extension or real CT reconstruction. For a short CUDA run on your dataset, see `python scripts/smoke_qutcc_fullq.py --help`.

The reconstruction baseline is Chen et al., *Cross-view Generalized Diffusion Model for Sparse-view CT Reconstruction* (MICCAI 2025). The continuous quantile conditioning is inspired by [QUTCC](https://arxiv.org/abs/2507.14760v2); this code does not reproduce its conformal calibration. The [torch-radon license](torch-radon/LICENSE) is separate from the [project license](LICENSE).
