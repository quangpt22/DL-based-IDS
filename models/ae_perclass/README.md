
# Autoencoder per Class for Intrusion Detection

## 1. Overview

This model implements a per-class autoencoder approach
for network intrusion detection on the CIC-IDS2017 dataset.

One autoencoder is trained independently for each known
class. Classification is performed by selecting the class
with the minimum normalized reconstruction error.

The model also supports zero-day detection using a
validation-calibrated suspicious score threshold.

## 2. Model Architecture

Each autoencoder uses a fully connected encoder
and a symmetric decoder.

Architecture:

    Input -> 64 -> 32 -> Latent
    Latent -> 32 -> 64 -> Output

The input dimension is determined dynamically from
the dataset.

The latent dimension is selected through validation-based
hyperparameter tuning for each dataset.

- Hidden activation: ReLU
- Output activation: Linear
- Loss function: Mean Squared Error
- Optimizer: Adam
- Early stopping: Validation reconstruction loss

## 3. Reconstruction Error Normalization

Each autoencoder may produce reconstruction errors
with different distributions.

To make errors comparable, log reconstruction errors
are standardized using class-specific statistics
estimated exclusively from the validation set.

    log_error = log(MSE + epsilon)

    normalized_error = (log_error - mean) / std

A minimum standard deviation is used to prevent
numerical instability.

## 4. Classification and Zero-Day Detection

The predicted class is the known class with
the lowest normalized reconstruction error.

The suspicious score is the minimum normalized
reconstruction error across all known autoencoders.

In zero-day mode, a flow is rejected as SUSPICIOUS
when its suspicious score exceeds the selected
threshold.

SUSPICIOUS is represented by ID -1.

## 5. Threshold Selection

Threshold selection is performed exclusively
on the validation set.

Incorrectly classified validation samples are
treated as positive proxies, while correctly classified
samples are negative proxies.

Youden's J statistic is used:

    J = TPR - FPR

A conservative validation-based fallback is used
when either proxy group contains insufficient samples.

The held-out class is never used for training,
normalization, tuning, or threshold selection.

## 6. Hyperparameter Tuning

Tuning is performed separately for each dataset.

Search space:

- Latent dimensions: 8, 16
- Learning rate: 0.001

The primary selection metric is validation Macro-F1.

Tie-breakers:

1. Higher validation accuracy.
2. Smaller latent dimension.

Tuning uses model seed 0.

## 7. Dataset Protocol

The model uses the shared preprocessed dataset
provided through data.data.load_split.

No additional dataset splitting or scaling is performed.

Evaluation datasets:

- normal
- zeroday_DDoS
- zeroday_PortScan
- zeroday_Web_Attack
- zeroday_Bot

Final experiments use seeds 0, 1 and 2,
giving 15 experimental runs.

## 8. Requirements

- Python
- PyTorch
- NumPy
- scikit-learn
- pandas
- matplotlib
- PyYAML
- pytest

Install dependencies:

    python -m pip install torch numpy scikit-learn pandas matplotlib pyyaml pytest

All commands should be executed from the repository root.

## 9. Running Experiments

Run unit tests:

    python -m pytest models/ae_perclass/tests -v

Tune all datasets:

    python -m models.ae_perclass.tuning --dataset all

Run all final experiments:

    python -m models.ae_perclass.run_all --dataset all --resume

Run a specific experiment:

    python -m models.ae_perclass.run_all --dataset normal --seed 0

Regenerate summary:

    python -m models.ae_perclass.run_all --summary-only

## 10. Evaluation Metrics

Normal classification:

- Accuracy
- Macro-F1
- Weighted-F1
- Per-class precision, recall, F1 and accuracy
- Benign false-positive rate
- Attack detection rate
- Confusion matrix

Zero-day detection:

- AUROC
- Detection rate
- False alarm rate
- Destination breakdown
- Open-set Macro-F1
- Known Macro-F1
- Confusion matrix

Training and inference times are also recorded.

Results are aggregated across three seeds using
mean and sample standard deviation.

## 11. Project Structure

    ae_perclass/
    |-- config.yaml
    |-- model.py
    |-- train.py
    |-- classifier.py
    |-- threshold.py
    |-- evaluate.py
    |-- tuning.py
    |-- run_all.py
    |-- tests/
    |-- results/
    |-- artifacts/
    |-- README.md

Trained weights are stored under artifacts/
and must not be committed to Git.

## 12. Testing

The test suite covers:

- Autoencoder output shape
- Classifier output shapes
- Global class ID mapping
- Synthetic unseen-class detection
- Small-class training
- Model save/load consistency
- CPU seed reproducibility
- Threshold selection and fallback
- Threshold save/load
- Normal and zero-day evaluation metrics

## 13. Limitations

Autoencoders may reconstruct unseen traffic well,
particularly when its feature distribution resembles
a known class.

Therefore, high known-class classification performance
does not guarantee successful zero-day detection.

Small classes may produce less stable normalization
statistics.

Reusing the validation set for early stopping,
normalization, tuning and threshold selection may
introduce optimistic validation estimates.

The hyperparameter search space is intentionally small
and does not guarantee a globally optimal architecture.

Inference requires reconstruction through every known
autoencoder, increasing computational cost as the
number of known classes grows.

Reproducibility is verified on CPU and may vary
across hardware and software environments.
