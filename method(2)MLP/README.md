# Method 2 · L2-regularized MLP

This folder contains the NumPy MLP for CSC311 Project Part 2. The locked family finalist uses 176 inputs, 32 ReLU hidden units and three softmax outputs. It was fitted on 522 training responses and correctly classified 150 of 174 external-validation responses. The sealed internal test is reserved for the eventual project-wide winner.

## Files

| File | Purpose |
|---|---|
| [mlp_analysis.md](mlp_analysis.md) | Methodology, MLE and MAP interpretation, metrics, ablations and errors |
| [train_mlp.py](train_mlp.py) | Grouped cross-validation, tuning, model selection and export |
| [mlp_model.py](mlp_model.py) | Forward propagation, backpropagation, mini-batch training and probability prediction |
| [mlp_model.npz](mlp_model.npz) | Frozen NumPy arrays W1, b1, W2 and b2 |
| [mlp_config.json](mlp_config.json) | Selected configuration, epoch count, class order, feature order and recorded scores |
| [mlp_preprocessor.json](mlp_preprocessor.json) | Frozen vocabulary, numerical transformations and feature schema |
| [training_history.csv](training_history.csv) | One row per pipeline, seed, outer fold and inner training epoch. Loss columns contain mean unpenalized NLL. |
| [figures/](figures/) | Learning curves, hyperparameter comparisons and validation confusion matrix |
| [results/](results/) | Fold scores, tuning decisions, probabilities and the softmax comparison |

## Predict from survey responses

Run from this folder using Python with NumPy and pandas. The input CSV uses the twelve original survey question headers. Predictions follow input row order.

```python
from pred import predict_all
labels = predict_all("responses.csv")
```

The prediction-only files are `pred.py`, `mlp_model.py`, `features.py`, `price.py`, `survey_cleaning.py`, `mlp_config.json`, `mlp_preprocessor.json` and `mlp_model.npz`. Keep them together if copying the predictor.

## Reproduce the training experiment

Place this folder at the repository root beside the shared `processed_v0/` folder. From inside this folder, run the following command. The default output is a separate `reproduction/` directory.

```sh
python3 train_mlp.py --processed ../processed_v0 --workers 4
```

The original run used Python 3.12.5, NumPy 2.2.1 and pandas 2.2.3. The runner writes per-epoch history, pooled and fold-level results, the full experiment config and an inference bundle. The five outer folds group all responses from a respondent together. Within each outer fit, a separate grouped stopping set selects the epoch before refitting. The MLP hyperparameters and duration were locked before external validation.

To regenerate the three PDFs from the packaged results, run the scripts below from this directory with pdflatex and PGFPlots installed.

```sh
python3 analysis_tools/plot_learning_curves.py
python3 analysis_tools/plot_hyperparameters.py
python3 analysis_tools/plot_validation_errors.py
```

[GitHub issue #2](https://github.com/SKEla4ever/CSC311_Project_0/issues/2)
