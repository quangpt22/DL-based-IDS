# MLP Network Intrusion Detection Pipeline

This repository contains a NumPy-based Multi-Layer Perceptron (`MLPClassifier`) pipeline for network intrusion detection across five dataset splits (`normal`, `zeroday_DDoS`, `zeroday_PortScan`, `zeroday_Web_Attack`, and `zeroday_Bot`), including validation-only hyperparameter tuning, 3-seed evaluation, and open-set zero-day scoring.

## Project Structure

- `models/mlp/config.yaml` — Base hyperparameters (`epochs: 100`, `batch_size: 256`, `patience: 8`), `seeds: [0, 1, 2]`, `score_method`, tuning grid, and per-dataset overrides.
- `models/mlp/model.py` — `MLPClassifier` implementation (He initialization, Adam, weighted cross-entropy + L2, early stopping on validation loss, configurable `dtype` and `eval_batch_size`, context-managed `.npz` save/load).
- `models/mlp/evaluate.py` — Normal and zero-day evaluation routines, single-pass chunked scoring (`max_prob` and `energy`), Youden's J threshold selection with `np.nextafter(thr, -np.inf)`, confusion matrix CSV export, and loss plots.
- `models/mlp/run_all.py` — End-to-end runner with single-threaded BLAS defaults, per-dataset validation-only grid search, `seed=0` model reuse in Phase 2, and `ddof=1` summary statistics.
- `tests/test_mlp_pipeline.py` — `pytest` verification suite covering config merging, `float64`/`float32` save/load parity, chunked zero-day scoring, and `ddof=1` checks.
- `run_all.ps1` — PowerShell launcher that sets thread/buffering environment variables, runs `pytest`, and streams unbuffered logs to `models\mlp\run_all.log`.

## Key Optimizations & Reliability Fixes

- **BLAS thread containment:** Sets `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before NumPy loads to reduce CPU contention.
- **Chunked & single-pass inference:** Evaluates validation and test splits in bounded chunks (`eval_batch_size`, default `4096`) and reuses logits/probabilities across prediction and anomaly scoring in `evaluate_zeroday`.
- **Phase 2 `seed=0` reuse:** Reuses the winning `seed=0` tuning model when evaluating `seed=0` in Phase 2 instead of retraining from scratch.
- **Safer persistence & indexing:** Uses `with np.load(...)` on Windows, validates `batch_size`/`epochs`/`patience`/`eval_batch_size`, normalizes `dtype` to JSON-safe strings, and handles `class_weight` safely.
- **Academic rigor:** Uses sample standard deviation (`ddof=1`) across seeds and `np.nextafter(thr, -np.inf)` for threshold boundary handling.

## Running the Pipeline

### PowerShell Launcher (Recommended)

```powershell
.\run_all.ps1
```

### Manual One-Liner (Test + Unbuffered Run)

```powershell
python -m pytest tests\test_mlp_pipeline.py
python -u -m models.mlp.run_all
```

## Outputs & Artifacts

- `models/mlp/run_all.log` — Unbuffered execution log.
- `models/mlp/results/best_configs.json` — Selected `(hidden_dims, lr)` per dataset from `val_macro_f1`.
- `models/mlp/results/tuning_trials.csv` — Per-trial validation scores and runtimes.
- `models/mlp/results/summary.csv` — Mean and `ddof=1` standard deviation across seeds.
- `models/mlp/results/<dataset>/seed<seed>.json` — Per-seed metrics, threshold, and recorded config.
- `models/mlp/results/<dataset>/loss_seed<seed>.png` & confusion matrix CSVs — Training curves and evaluation matrices.
- `models/mlp/artifacts/<dataset>/seed<seed>/` — Saved `weights.npz` and `meta.json` checkpoints.

## Operational Notes

- **Avoid parallel `run_all` instances:** Running multiple pipelines simultaneously shares CPU caches/RAM and can cause file-write contention on shared logs and CSVs.

- **Watch for `float64` + wide-layer outliers:** `zeroday_Web_Attack` (`patience: 12`) can exhibit long spikes on `[256, 128]` under single-threaded `float64` execution; if your evaluation rules allow it, benchmark `dtype: float32` in `config.yaml` and compare against `float64` baselines.