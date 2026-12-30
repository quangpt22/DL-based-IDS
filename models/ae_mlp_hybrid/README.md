# AE-MLP Hybrid IDS (`models/ae_mlp_hybrid`)

Two-stage Intrusion Detection System combining a supervised MLP classifier (`models.mlp.model.MLPClassifier`) with a benign-only PyTorch Autoencoder (`BenignAutoencoder`) for known-class classification and open-set zero-day abstention (`SUSPICIOUS = -1`).

## Architecture & Routing

1. **Stage 1 — MLP Classifier:** Predicts class probabilities over known traffic classes using the team's MLP implementation (`use_mlp_stub: false` by default). Computes `mlp_score = 1 - max(proba)`.
2. **Stage 2 — Benign-Only Autoencoder:** Trained strictly on `BENIGN` (`y == 0`) training/validation flows to compute reconstruction MSE (`ae_error`).
3. **Threshold Calibration:** Uses Youden's $J$ on validation data (with a fallback quantile when proxy sample counts fall below `min_proxy_samples`), producing `mlp_threshold` ($t_{\text{mlp}}$) and `ae_threshold` ($t_{\text{ae}}$).
4. **Unified Hybrid Score & Decision Rule:**
   - $\text{norm\_mlp} = \text{mlp\_score} / t_{\text{mlp}}$
   - $\text{norm\_ae} = \text{ae\_error} / t_{\text{ae}}$ (when `mlp_pred == 0`, else `0.0`)
   - $\text{hybrid\_score} = \max(\text{norm\_mlp}, \text{norm\_ae})$
   - Routes to `SUSPICIOUS (-1)` if $\text{hybrid\_score} > 1.0$, otherwise `mlp_pred`.

## Configuration & Standards (`config.yaml`)

- **Epoch budget:** `epochs: 100` for both MLP and Autoencoder, with unified `epochs` key propagation and fallback compatibility.
- **Team MLP integration:** `use_mlp_stub: false` (sklearn stub remains only as a fallback/test hook).
- **Validation grid search (`tune_on_val`):** Searches MLP `hidden_dims` (`[64, 32]`, `[128, 64]`, `[256, 128]`) and AE `latent_dim` (`8`, `16`, `24`), then restores full epoch budgets while preserving locked `dataset_overrides`.
- **Datasets:** `normal`, `zeroday_DDoS`, `zeroday_PortScan`, `zeroday_Web_Attack`, and `zeroday_Bot` across seeds `[0, 1, 2]`.

## Evaluation & Output Schemas

- **Normal (`evaluate_normal`):** Writes `seed{seed}.json` and `seed{seed}_cm.csv` with `accuracy`, `macro_f1`, `weighted_f1`, `benign_fpr`, `attack_detection_rate`, `per_class`, `macro_f1_unflagged`, `rejection_rate`, `mlp_standalone`, `thresholds`, and `config`.
- **Zero-day (`evaluate_zeroday`):** Writes `seed{seed}.json`, `seed{seed}_cm.csv`, and `ae_dist_seed0.png` (for seed `0`). Computes `auroc`, `detection_rate`, and `false_alarm_rate` for the held-out attack against **all remaining flows**, plus `open_set_macro_f1` (all classes + `SUSPICIOUS`), `known_macro_f1`, `destination_breakdown`, `thresholds`, and `config`.
- **Summary aggregation (`run_all.py`):** Produces `results/summary.csv` with separate `*_mean` and `*_std` columns using sample standard deviation (`ddof=1`) across `mlp_only`, `ae_only`, and `hybrid`.

## Running Tests & Sweeps

```powershell
# Unit & schema tests
python -m pytest -q models/ae_mlp_hybrid/tests/test_hybrid.py

# Full multi-dataset sweep
python -m models.ae_mlp_hybrid.run_all
```