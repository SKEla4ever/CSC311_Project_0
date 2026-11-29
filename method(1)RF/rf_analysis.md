# Random Forest for sport identification

The locked forest correctly classified **156 of 174 external-validation responses (89.66%)**. In development its grouped out-of-fold accuracy was **91.95%** with the deployment seed and **91.76%** averaged over three seeds. Song and Colour carry most of the signal: shuffling either one on held-out rows costs 14.5 and 11.9 percentage points. Most errors are Soccer rows that lack Soccer's usual clues. The forest's probabilities are too cautious: its mean top probability was 72% on rows it classified 92% correctly.

## 1. Model and inputs

The model is a bagged ensemble of 200 classification trees. Each tree is grown on a bootstrap sample of the fitting rows, chooses splits by entropy, and considers a random subset of features at every node. The forest's probability for a sport is the average of the trees' leaf class distributions. Class weights, pruning and out-of-bag scoring are not used. Out-of-bag accuracy would be biased here because one respondent's three rows can fall on both sides of a bootstrap sample.

Inputs are the shared `rf` representation of the V0 cleaner, rebuilt from the cleaned columns:

| Field | Columns |
|---|---|
| Ease, Strategy, Injury, Individual | Value with the fitting median filled in when unanswered, plus an unavailable flag |
| Price | log(1 + amount) with median fill, plus unavailable, range, upper-bound, foreign, unspecified-currency and zero flags |
| Location, Season, Music, Colour | One column per known option, an unseen-option flag, and status flags |
| Food, Song, Feeling | One presence column per retained word, plus status flags |

`rf_model.transform_cleaned` builds these columns from a cleaned row and a saved schema. It fits nothing. For every fold and for the full training set, the rebuilt cap-100 matrix equals the shared `fit_rf`, `eval_rf` and `train_rf` matrices exactly, and the script stops if it does not. IDs and row order are never inputs.

## 2. Training and selection

The search used the five supplied respondent-grouped folds of the original training partition (522 rows, 174 people). Medians, option lists and vocabularies come from each fold's fitting rows only. Every reported held-out probability was produced by the exported NumPy forest, not by the training library.

**Stages.** Each stage wrote its ordered plan to `experiments/` before any of its scores existed.

1. **Grid, 24 settings.** Maximum depth {4, 8, 12, none} × minimum leaf size {1, 3, 8} × features per split {⌊√D⌋, ⌊D/2⌋}, with all text at a 100-word cap and seed 42.
2. **Text comparisons, 8 new pipelines.** For each of the best two grid settings: structured only, structured + Song words, and all text at caps of 50 and 200.
3. **Ablations, 2 pipelines.** The current best with the whole Price field removed, and with the whole Song field removed.
4. **Boundary extension, 2 pipelines.** √D was the smallest grid value for features per split and won every matched comparison, so the two unused follow-up slots tested ⌊√D⌋/2 and 2⌊√D⌋ on the current best. This stage was added after seeing the grid and before any validation scoring.
5. **Seed stability.** The best two pipelines were repeated with seeds 7 and 2026.

That is **36 distinct pipelines**, 12 beyond the grid, which is the proposal's cap. The 200-word vocabulary was rebuilt from the cleaned tokens with the cleaner's rule (at least three distinct respondents, ranked by document frequency, then alphabetically). Its first 100 words reproduce every saved vocabulary.

**Selection rule.** The leader is the pipeline with the highest pooled accuracy. A candidate joins the practical-tie set if it is within one percentage point of the leader and its paired 95% respondent-bootstrap interval for the accuracy difference includes zero (2,000 resamples of whole respondents, seed 311). Within the set the order is macro-F1, exported model-plus-schema bytes, NLL, then configuration order. For the final choice between the two seed-tested pipelines, accuracy, macro-F1, NLL and the bootstrap differences were averaged over the three seeds.

**Result.** The locked forest uses **maximum depth 12, minimum leaf size 1, ⌊√D⌋ features per split, and a 200-word cap**. Fitted on all 174 training respondents it has 420 input columns (100 Food, 99 Song and 144 Feeling words), tries 20 features per split, and holds 30,484 nodes. Its fold accuracies with seed 42 were 89.52%, 93.33%, 89.52%, 96.19% and 91.18%.

The 100-word and 200-word versions of this forest are effectively tied. Both scored 91.95% with seed 42. Over three seeds they averaged 91.51% and 91.76%, a paired difference (cap 200 minus cap 100) of +0.26 percentage points with a 95% respondent-bootstrap interval of −0.38 to +0.83 percentage points. The rule broke the tie on mean macro-F1. The only difference between them is 44 extra Feeling words.

## 3. Depth, leaf size and overfitting

Held-out accuracy, with accuracy on the fitting folds in parentheses. All text, 100-word cap, seed 42.

| Maximum depth | Leaf 1, √D | Leaf 3, √D | Leaf 8, √D | Leaf 1, D/2 | Leaf 3, D/2 | Leaf 8, D/2 |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 89.66 (91.81) | 88.89 (90.90) | 88.70 (90.47) | 84.48 (87.69) | 84.10 (87.21) | 83.52 (86.59) |
| 8 | 90.61 (97.18) | 90.42 (94.40) | 89.85 (92.15) | 87.93 (97.80) | 87.36 (94.97) | 86.78 (91.57) |
| 12 | **91.95** (99.19) | 91.00 (95.79) | 89.66 (92.15) | 88.70 (99.43) | 87.36 (96.74) | 86.97 (91.57) |
| None | 91.76 (99.43) | 91.38 (95.74) | 89.66 (92.15) | 88.51 (99.43) | 87.55 (96.84) | 86.97 (91.57) |

![Held-out and fitting-fold accuracy across the depth and leaf-size grid, for both feature-subset sizes.](figures/grid.png)

- **Deeper trees memorize the fitting rows, and the average still generalizes.** With leaf size 1, fitting accuracy rises from 91.8% at depth 4 to 99.4% with no limit. Held-out accuracy rises too, from 89.7% to about 92%, and flattens after depth 12. The gap between the two grows from 2.2 to 7.7 points without held-out accuracy falling.
- **Larger leaves reduce the gap by lowering both numbers.** Leaf size 8 holds fitting accuracy to 92.2% and held-out accuracy to 89.7%. Restricting the trees costs about two points and buys nothing.
- **Depth 12 and no limit are tied.** They differ by one row (0.19 points) on seed 42. The depth-12 forest is a third smaller (510,545 against 769,105 bytes), which is what the rule's size tie-break rewards.

**Features per split matters more than depth or leaf size.** At depth 12 and leaf size 1:

| Features tried per split | Held-out accuracy | NLL | Brier | Mean top probability |
|---|---:|---:|---:|---:|
| ⌊√D⌋/2, about 9 | 91.57% | 0.489 | 0.246 | 65.3% |
| ⌊√D⌋, about 18 | **91.95%** | 0.402 | 0.199 | 72.3% |
| 2⌊√D⌋, about 36 | 90.80% | 0.353 | 0.176 | 77.1% |
| ⌊D/2⌋, about 170 | 88.70% | **0.333** | **0.176** | 83.1% |

Accuracy peaks at √D and falls by 3.3 points at D/2. When a tree may inspect half of all columns, nearly every tree opens with the same few strong clues, so the trees agree with each other and averaging corrects less. Probability scores move the other way: similar trees give sharper averages, and the √D forest spreads its votes. The selection rule ranks accuracy first, so √D was chosen, at the cost of cautious probabilities (Section 6).

## 4. Structured and text features

All rows use depth 12, leaf size 1, √D and seed 42. Structured features include every response-status flag. Removing a field also removes its status flags.

| Inputs | Pooled accuracy | Macro-F1 | NLL | Brier |
|---|---:|---:|---:|---:|
| Structured only | 87.93% | 0.879 | 0.420 | 0.218 |
| Structured + Song words, cap 100 | 91.57% | 0.916 | **0.360** | **0.178** |
| Structured + all words, cap 50 | 91.76% | 0.917 | 0.377 | 0.185 |
| Structured + all words, cap 100 | **91.95%** | **0.919** | 0.402 | 0.199 |
| Structured + all words, cap 200 | **91.95%** | **0.919** | 0.405 | 0.200 |
| Cap 100, entire Price removed | 90.61% | 0.906 | 0.405 | 0.201 |
| Cap 100, entire Song removed | 89.46% | 0.894 | 0.454 | 0.233 |

Text adds 4.0 points over structured features, and Song words alone supply 3.6 of them. Food and Feeling words add two more correct rows. Raising the cap from 50 to 100 adds one row, and from 100 to 200 adds none. Removing Song costs 2.5 points. Removing Price costs 1.3 points (seven rows), so Price stays.

Adding Food and Feeling words worsens NLL and Brier while accuracy barely moves. About 200 weak word columns dilute the random feature subsets, so fewer trees see a strong clue at each node and the votes spread.

## 5. Feature importance

The primary measure is **grouped permutation importance on held-out folds**. For each fold, all columns of one survey field were shuffled together across that fold's evaluation rows, the fold's forest re-scored them, and the five folds were pooled. This was repeated 30 times per field. Grouping by field keeps a field's option, word and status columns consistent with one another, and using held-out rows measures what the forest relies on to generalize.

| Field | Columns | Held-out accuracy lost (points, ± SD over repeats) | NLL increase | Share of impurity reduction |
|---|---:|---:|---:|---:|
| Song | 102 | 14.5 ± 1.1 | 0.187 | 24.1% |
| Colour | 22 | 11.9 ± 1.1 | 0.178 | 19.0% |
| Location | 10 | 5.5 ± 1.1 | 0.103 | 10.8% |
| Music | 14 | 3.7 ± 0.7 | 0.069 | 10.1% |
| Season | 7 | 1.4 ± 0.5 | 0.033 | 4.7% |
| Food | 103 | 1.3 ± 0.6 | 0.027 | 10.3% |
| Price | 7 | 1.1 ± 0.4 | 0.013 | 3.6% |
| Injury | 2 | 1.1 ± 0.4 | 0.012 | 2.8% |
| Ease | 2 | 1.0 ± 0.4 | 0.020 | 4.0% |
| Individual | 2 | 0.7 ± 0.3 | 0.009 | 1.7% |
| Feeling | 147 | 0.4 ± 0.4 | 0.010 | 7.9% |
| Strategy | 2 | 0.1 ± 0.2 | 0.001 | 1.0% |

![Grouped permutation importance on held-out folds beside impurity-based importance, by survey field.](figures/importance.png)

- **Four fields do most of the work:** Song, Colour, Location and Music.
- **Impurity importance overstates wide fields.** Food and Feeling collect 10.3% and 7.9% of the impurity reduction through 250 word columns, yet shuffling them costs 1.3 and 0.4 points. Impurity credit accumulates over many small splits on the fitting rows, including splits that do not generalize.
- **Permutation importance is not the cost of dropping a field.** Shuffling Song costs 14.5 points, while a forest retrained without Song loses 2.5 (Section 4). The fitted forest leans on Song, and a retrained one recovers most of that from Colour, Location and Music.

The strongest single columns by impurity are the Song word "waka" (6.1%), Colour orange (6.0%), Colour green (5.8%), indoor facility (5.0%), the Ease rating (4.0%), Colour blue (3.8%), winter (3.4%) and Latin music (3.1%). The full list is in `experiments/feature_importance.csv`.

## 6. Seeds, errors and probability quality

**Seed stability.** Seeds change the bootstrap samples and the feature subsets, never the folds or the features.

| Pipeline | Seed 42 | Seed 7 | Seed 2026 | Mean | Labels agreeing with seed 42 |
|---|---:|---:|---:|---:|---:|
| Depth 12, leaf 1, √D, cap 200 (locked) | 91.95% | 91.57% | 91.76% | 91.76% | 97.1%, 97.9% |
| Depth 12, leaf 1, √D, cap 100 | 91.95% | 91.00% | 91.57% | 91.51% | 96.2%, 97.9% |

The locked forest moves by two rows across seeds. Between 2% and 3% of individual predictions change with the seed, so differences of a few rows between pipelines are within seed noise. Seed 42 is the declared deployment seed and was not chosen for its score.

**Which sports are confused.**

| True sport | OOF predictions B / BB / S | OOF precision / recall | External predictions B / BB / S | External precision / recall |
|---|---|---|---|---|
| Baseball | 166 / 3 / 5 | .878 / .954 | 55 / 2 / 1 | .821 / .948 |
| Basketball | 8 / 165 / 1 | .927 / .948 | 4 / 53 / 1 | .930 / .914 |
| Soccer | 15 / 10 / 149 | .961 / .856 | 8 / 2 / 48 | .960 / .828 |

Soccer is the weak class: 25 of the 42 held-out errors and 10 of the 18 external errors are Soccer rows, mostly predicted as Baseball. A Soccer prediction is rarely wrong (precision .96). Soccer recall was 85.6%, 85.1% and 86.2% across the three seeds, so this is not a seed effect.

**Why.** The misclassified rows lack their sport's usual clues (`experiments/error_clues.csv`).

- **Soccer.** Of the 149 correctly classified Soccer rows, 59% mention "waka", 61% chose green and 48% chose Latin music. Of the 25 misclassified rows, 0%, 0% and 4% did. Almost half of them (48%) chose blue, which 54% of correctly classified Baseball rows chose.
- **Basketball.** None of its 9 errors chose orange (58% of correct rows), and 22% chose an indoor facility (98% of correct rows).
- **Baseball.** Half of its 8 errors chose green (2% of correct rows) and none chose blue.

**Missing answers.** Accuracy was 93.0% on the 430 rows with a Song answer and 87.0% on the 92 without one. It was 93.2% when all three text fields were answered and 66.7% (6 of 9) when none were. Five rows have every field unanswered. They are indistinguishable to any model, and three of them count as errors.

**Respondents.** 137 of 174 respondents had no error, 32 had one and 5 had two. No respondent had all three rows wrong.

**Probability quality.**

| Evaluation | Correct | Accuracy (95% respondent bootstrap) | Macro-F1 | NLL | Brier | Mean top probability |
|---|---:|---:|---:|---:|---:|---:|
| Grouped OOF, seed 42 | 480/522 | 91.95% (89.46–94.25%) | 0.919 | 0.405 | 0.200 | 72.20% |
| Locked external validation | 156/174 | 89.66% (84.48–94.25%) | 0.897 | 0.456 | 0.231 | 68.53% |

NLL floors entries at 1e-12 and renormalizes each row. This clipped 2 OOF entries and none on validation. Brier sums squared errors over the three classes. Uniform predictions would score 1.099 and 0.667.

The forest is **under-confident**. The 182 held-out rows with a top probability between 0.6 and 0.8 averaged 70.8% confidence and were 95.6% correct. The 176 rows between 0.8 and 0.95 were 99.4% correct. The 138 rows below 0.6 averaged 50.0% confidence and were 76.1% correct. Errors had a mean top probability of 51.5% against 74.0% for correct rows, so low confidence does mark the risky rows. The labels are more reliable than the probabilities suggest. Anyone averaging these probabilities with another model's should account for that.

## 7. Export and checks

`rf_model.npz` stores the forest as flat arrays: per-tree offsets, and for every node its feature index, threshold, two child indices and three class counts. It is 490,036 bytes, 16 bytes per node. `rf_config.json` (18,363 bytes) stores the hyperparameters and the inference schema: medians, option lists, status lists, vocabularies and the ordered column names. Inference imports only NumPy and the standard library.

- **Exact thresholds.** The training library compares float32 inputs with float64 midpoints. Each threshold is rounded down to float32, which leaves every such comparison unchanged, so the half-size thresholds lose nothing.
- **Exact leaves.** Leaves store integer class counts, and probabilities are computed from them at inference.
- **Parity.** After every fit in every stage, the exported forest's probabilities were compared with the training library's on the fitting rows, with a tolerance of 1e-9. The final export was written, reloaded from disk and compared again.
- **Order and batch size.** Reversing the rows, or scoring only the first seven, gives identical per-row output.

## 8. Conclusion and limits

The Random Forest is a competitive candidate: 91.8% in grouped cross-validation and 89.7% on the 58 external-validation respondents, a drop of about two points. It depends mainly on Song, Colour, Location and Music, and it degrades on rows with no text answers and on Soccer rows without Soccer's usual clues.

- The development estimate was reused for selection, and the external partition is small. Its interval spans ten points.
- Tree depth, leaf size, vocabulary cap and seed all move accuracy by less than the seed noise near the optimum. Only features per split and the presence of Song words clearly matter.
- The exported parameters use the original 174 training respondents. The protocol reserves the refit on training plus validation, and the single sealed-test evaluation, for the family the team selects. `test_cleaned.csv` was not opened.
- Retraining reproduces these trees exactly only with the recorded scikit-learn version (1.9.1). The export itself does not depend on it.

## Reproduction and integration

Run these from the method folder with Python, NumPy, scikit-learn and Matplotlib installed. The first command takes about 80 seconds.

```sh
python train_rf.py
python train_rf.py --validate-locked
```

The first command verifies the features, runs every stage, exports the finalist and writes the logs and figures. The second loads that export and scores the validation partition. `--data` and `--out` select other paths. Pass rows from the shared semantic cleaner to `rf_model.predict_proba(rows)`; the class order is `load_model()[0]["classes"]`. The team's raw-survey entry point must apply the shared cleaner before calling this module.

`experiments/` holds the ordered stage plans, every practical-tie comparison (`selection.json`), per-run metrics including fitting-fold accuracy, node counts and bytes (`cv_results.csv`), importance tables, error breakdowns, and held-out and validation predictions with IDs. In `grid_predictions.npz`, `probabilities` follows the row order of `cv_results.csv`, then `row_index`, then the exported class order. The metric, bootstrap, interval and selection functions match `method(3)NaiveBayes/train_nb.py`, so the two families' numbers are directly comparable.
