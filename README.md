# Virtual H&E Staining of GI Biopsies: GcGAN

`vhe-gcgan` trains the GcGAN baseline for the Virtual H&E GI benchmark. Each model lives in its own sibling repository sharing a single Python environment and dataset directory.

## Model Overview & Frozen Protocol

GcGAN translates unstained brightfield patches (`tho`) into virtual H&E patches (`he`) using unpaired training data with 90-degree clockwise geometry consistency (`rot90_cw`). This is a re-implementation built on CUT network blocks; see [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and license terms.

| Setting | Value |
|---|---|
| Total steps | `41,000` |
| Batch size | `4` |
| Crop size | `384 x 384` |
| Precision | `float32` |
| Seed | `2026 + fold` (folds `0..4`) |
| Learning rate | `2e-4` (constant first half, linear decay to `0`) |
| Pool size / losses | `50` / `lambda_G = 1`, `lambda_AB = 10`, `lambda_gc = 2`, `identity = 0.5` |
| Exported `netG_AB` checkpoints (`ema` & `raw`) | `gen_010250`, `gen_020500`, `gen_030750`, `gen_041000` (8 files/fold) |

All four models share the exact same 5 patient-disjoint folds (`0..4`), `384 x 384` crop size, `float32` precision, and D4 augmentation. Do not modify frozen hyperparameters, batch size, or crop size even if memory is tight.

## System Requirements

- Apple Silicon Mac (macOS >= 14.0) with native `arm64` Python 3.12 (not Rosetta). Linux machines with CUDA GPUs are also supported.
- Memory: 256 GB unified memory recommended when running all four models concurrently (~170 GB combined VRAM/unified GPU memory estimate; GcGAN alone uses ~23.4 GB peak on A100, and `verify_env.py` requires >= 28 GB available GPU memory). If memory runs low, close other apps or run fewer models concurrently; never reduce batch size.
- Disk: >= 200 GB free space recommended before downloading data (unpacked 5-fold dataset in `../vhe-data` plus archive headroom, ~10 GiB per repo for `runs/` and `results/`, and one shared `.venv`).
- Network: needed only for package installation and downloading data; training runs offline.
- Power: keep the machine plugged in and disable automatic OS restarts during data unpacking and training.
- Reference speed: ~5.6 hours/fold on a single A100 GPU (measured directly on your machine by `verify_env.py`).

## Setup

Install native `arm64` Python 3.12 (from `python.org` or `brew install python@3.12`). In a common parent directory, clone all five sibling repositories side-by-side:

```bash
git clone https://github.com/hongphuoc6104/vhe-cyclegan
git clone https://github.com/hongphuoc6104/vhe-cut
git clone https://github.com/hongphuoc6104/vhe-gcgan
git clone https://github.com/hongphuoc6104/vhe-proposed
git clone https://github.com/hongphuoc6104/vhe-eval
```

All five repositories share the same `requirements.lock`. Create one shared virtual environment in the parent directory (or inside one repo) and install the locked packages:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r vhe-gcgan/requirements.lock
```

Activate `.venv` in every new terminal session before running Python commands.

## Pre-Flight Check

Run the synthetic pre-flight verification before downloading data:

```bash
cd vhe-gcgan
python verify_env.py --synthetic
```

This checks locked package versions, verifies GPU-vs-CPU parity, runs a short synthetic train/resume test, estimates speed, and writes `logs/verify_env.json`. Proceed to full training only when the check passes.

## Data Preparation

1. Open the shared `Virtual_HE_GI` folder in Google Drive and download the entire folder to `Downloads` (all 5 `fold_{0..4}_trainval.tar` archives, all 5 `fold_{0..4}_test.tar` archives, and `SHA256SUMS.txt`). If Google Drive splits the download into `.zip` chunks, leave them intact in `Downloads` without renaming or unzipping.
2. Run `prepare_data.py` once from any of the training repos (with `.venv` activated):

```bash
python prepare_data.py
```

This unpacks all 5 folds into `../vhe-data`, verifies SHA-256 checksums against `SHA256SUMS.txt`, and verifies zero patient leakage across train/val/test splits. Training scripts only open `train_tho.npy` and `train_he.npy`; test archives are kept strictly for post-training evaluation in `vhe-eval`. To store data on another drive, set `"data_dir"` in `config.json` (see `config.example.json`). Do not redistribute the dataset.

## Training

Run all 5 folds sequentially (verifies all 5 folds exist before starting):

```bash
python run_all.py
```

Or run a single fold (`0..4`):

```bash
python train.py --fold 0
```

To train all four models concurrently, open four terminals, activate `.venv`, `cd` into each model repo, and run `python run_all.py`.

Outputs are saved under `runs/fold_0` through `runs/fold_4`. `log.jsonl` records metrics every 50 steps (`tail -f runs/fold_0/log.jsonl`), and stdout prints `step <n>/<total> | <speed>s/step | peak <mem>GB | G <g> | D <d>` every 500 steps.

## Resuming After Interruption

To pause cleanly, press `Ctrl+C` once and wait until the save message appears. Checkpoints (`latest.pt` and backup `latest_prev.pt`) are written every 500 steps or 20 minutes, whichever comes first.

To resume after interruption or reboot, activate `.venv`, `cd` into `vhe-gcgan`, and rerun the exact same command (`python run_all.py` or `python train.py --fold <k>`). Completed folds are skipped and in-progress folds resume from the latest valid checkpoint. Do not edit code, data, or files inside `runs/` while a fold is incomplete.

## Optional Result Bundling

After a fold finishes (once `runs/fold_<k>/TRAIN_DONE.json` exists), you can optionally pack its exported checkpoints and logs:

```bash
python pack_results.py --fold 0
```

Repeat for folds `1..4` to create `results/vhe-gcgan_fold<k>_results.tar.gz` and `.tar.gz.sha256`. Bundles contain no patient images.

## Post-Training Evaluation

Once training completes, run the 4-model evaluation and comparison suite from the sibling `vhe-eval` repository:

```bash
cd ../vhe-eval && python evaluate_all.py
```

## Troubleshooting

| Message / Symptom | Action |
|---|---|
| `command not found: python` or wrong Python version | Activate the shared `.venv` created with `arm64` Python 3.12; recreate `.venv` if built with another Python |
| Rosetta detected or no GPU found | Install native `arm64` Python 3.12 (`python.org` or Homebrew), recreate `.venv`, and reinstall `requirements.lock` |
| `ERROR: op ... failed` or differs from CPU | Verify macOS >= 14.0 and exact `requirements.lock` versions; inspect `logs/verify_env.json` |
| `WARNING: PYTORCH_ENABLE_MPS_FALLBACK is set` | Run `unset PYTORCH_ENABLE_MPS_FALLBACK` and rerun |
| `out of memory` or insufficient GPU memory | Close other applications or run fewer models concurrently; never reduce batch size |
| `STOP: non-finite loss (NaN/Inf)` or non-finite model state | Do not change settings; last valid checkpoint stays in `latest.pt`. Preserve `log.jsonl` and `non_finite.json` |
| `Resume refused: checkpoint settings differ` | Restore the original frozen code and data without altering `runs/` |
| `Failed to read any checkpoint` | Keep `runs/fold_<k>` intact for inspection; do not delete it |
| `Missing previously exported generator files` | Restore the missing `gen_*.pt` files under `runs/fold_<k>` |
| Missing data, SHA-256 mismatch, or insufficient disk space | Keep all `Virtual_HE_GI` archives and `SHA256SUMS.txt` intact in `Downloads`, free disk space, or update `data_dir` in `config.json` |
