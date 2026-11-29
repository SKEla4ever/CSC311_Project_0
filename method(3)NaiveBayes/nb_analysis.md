# Mixed-feature Naïve Bayes for sport identification

The locked model correctly classified **149 of 174 external-validation responses (85.63%)**. Its mean probability for its chosen sport was **95.01%**, so the predicted label was more reliable than the confidence attached to it. In development, adding Food, Song and Feeling words to the structured model raised grouped out-of-fold accuracy from **86.97% to 92.15%**. Song accounted for most of that improvement.

## 1. Probability model

Each row has one of three labels, ordered Baseball, Basketball and Soccer. For class $k$, field $q$, response status $s_q$ and field content $x_q$, the score is

$$
L_k=\log (N_k/N)+\sum_q\left[\log P(s_q\mid k)
+\mathbf 1_{\text{eligible}(s_q)}\log P(x_q\mid k,s_q)\right].
$$

Subtract the largest score before exponentiating, then divide by the sum of exponentials. The fitted prior is one third per sport. Grouping respondents protects the evaluation split. Their IDs and row order supply no evidence at inference.

| Field | Likelihood and assumption |
|---|---|
| Ease, log(1 + Price) | A Gaussian summarizes the class-specific center and spread. Ease is bounded, so this is an approximation. The log transformation compresses the long upper price tail and retains genuine zeros. Usable price subtypes share a content distribution. |
| Strategy, Injury, Individual Brilliance | A separate five-level categorical distribution per field and class allows arbitrary probabilities for adjacent Likert responses. |
| Location, Season, Music, Colour | Each eligible option contributes one Bernoulli presence or absence term. This accommodates several selections in one response. |
| Food, Song, Feeling | Each retained word contributes a field-specific Bernoulli term. Repeated words in the same answer contribute once. |
| Response status | A categorical distribution per field and class retains all declared statuses, including those absent from a fitting fold. |

**Missingness.** A missing Song answer contributes only the probability of its status. An observed Song whose words all fall outside the vocabulary contributes the observed status and the absence probabilities of every retained word. The same gating applies during fitting and scoring. Observed multi-select fields have an unseen-option indicator. Price content is eligible for single amounts, ranges, upper bounds, explicit zeros and number words. Explicit zero enters the Gaussian at log(1 + 0). Unavailable price readings contribute only their parse status.

## 2. Estimation and numerical checks

For a categorical outcome with $L$ levels, the estimate is $(n_\ell+\alpha)/(n+L\alpha)$. For each binary feature it is $(n_1+\alpha)/(n+2\alpha)$. Status probabilities use all fitting rows of the class. Content probabilities use only eligible rows. The Bernoulli scorer accumulates both log presence and log absence probabilities. Additive smoothing gives finite scores for levels and tokens absent in one class.

Gaussian parameters use the observed class mean and maximum-likelihood variance. A class with fewer than two usable readings borrows both pooled fitting estimates. Each variance is then bounded below by $\epsilon\max(v_{\rm pooled},10^{-8})$. A numeric field with zero pooled variance or no observations contributes only its status. Synthetic cases exercised the pooled fallback, the active variance floor and the constant-field path. Additional checks covered missing versus out-of-vocabulary Song, posterior normalization, batch order, and model export/reload.

## 3. Training and selection

The search used the five supplied respondent-grouped folds of the original training partition (522 rows, 174 people). Every row received one held-out prediction. For each fitting fold, eligible words occurred in at least three distinct respondents. Words were ranked by document frequency with lexical tie-breaking. Rebuilding the cap-100 vocabulary from the cleaned fitting rows reproduced every saved vocabulary. The implementation also checked status codes and eligible content against the shared NB matrices for every fold and the full training set.

The initial grid crossed four smoothing values (0.5, 1, 2, 5), three relative floors (0.001, 0.01, 0.1) and two vocabulary caps (50, 100). The staged comparisons added eight distinct pipelines, for **32 total**. Each stage saved its ordered plan before scoring. The first two initial configurations differed only in floor, so their follow-up text comparisons agreed. Deterministic NB needed one run per configuration.

The selection rule used pooled accuracy, then admitted candidates within one percentage point of the leader whose paired 95% respondent-bootstrap interval for the accuracy difference included zero. Within that set the tie-breakers were macro-F1, NPZ parameter plus serialized inference-schema size, NLL and configuration order. Exact accuracy ties for the initial leader used macro-F1, NLL and order. Bootstrap comparisons resampled whole respondents 2,000 times with seed 311. The selected configuration used **α = 1, ε = 0.001 and a cap of 100 per text field**. Fold accuracies in order were 89.52%, 93.33%, 88.57%, 94.29% and 95.10%.

## 4. What changed performance?

All rows below use α = 1 and ε = 0.001. Structured features include all response statuses. Removing a whole field also removes its status.

| Inputs | Pooled accuracy | Macro-F1 | NLL | Brier |
|---|---:|---:|---:|---:|
| Structured only | 86.97% | 0.870 | 0.405 | 0.186 |
| Structured + Song words, cap 100 | 91.19% | 0.912 | 0.313 | 0.142 |
| Structured + all words, cap 50 | 91.19% | 0.912 | 0.295 | 0.135 |
| Structured + all words, cap 100 | **92.15%** | **0.922** | 0.275 | 0.125 |
| Structured + all words, cap 200 | **92.15%** | **0.922** | 0.273 | 0.126 |
| Cap 100, entire Price removed | 91.95% | 0.919 | **0.263** | **0.120** |
| Cap 100, entire Song removed | 89.27% | 0.892 | 0.359 | 0.172 |

The first 50 additional words allowed per field raised accuracy by 0.96 percentage points. Increasing the cap to 200 produced identical aggregate accuracy and macro-F1 while increasing the model-plus-schema size from 42,206 to 46,270 bytes. The selected full-training vocabularies contain 100 Food, 99 Song and 100 Feeling words. Removing Price slightly improved probability quality while costing one correct prediction.

At cap 100, α = 0.5, 1, 2 and 5 yielded accuracies of 91.57%, 92.15%, 91.57% and 91.00%. Corresponding NLLs were 0.290, 0.275, 0.267 and 0.269. Moderate smoothing helped probability quality. The best accuracy occurred at α = 1. All three floors produced identical initial-grid metrics at fixed α and cap, so this experiment cannot identify a preferred floor from accuracy or probability quality. The lowest tested value won by configuration order.

![Grouped accuracy, NLL and Brier across the smoothing grid. Curves for the three floors overlap.](figures/grid.png)

## 5. Sport-specific evidence and errors

For each binary feature, the ranking uses the log probability of its presence given one sport minus the largest corresponding log probability among the other two sports. The probabilities are smoothed and conditional on an eligible field. The full training fit gives Baseball's Song token “take” a log ratio of 4.07, Basketball's orange Colour option 3.44, and Soccer's Song token “waka” 4.23. These describe individual positive clues. A prediction also incorporates statuses, absent bits and the other fields.

![Five strongest binary presence clues per sport against the strongest competing sport.](figures/feature_ratios.png)

Conditional independence is visibly imperfect. Among eligible Baseball Food answers, “sunflower” and “seeds” have a within-class binary correlation of 1.00. Among eligible Basketball Song answers, “space” and “jam” also have correlation 1.00. NB adds the two log likelihood terms separately, effectively letting one phrase supply repeated evidence. The correlation analysis required at least five presences and five absences per token in the class. These associations explain a mechanism for overconfidence. They do not isolate its causal contribution.

| True sport | OOF predictions B / BB / S | OOF precision / recall | External predictions B / BB / S | External precision / recall |
|---|---|---|---|---|
| Baseball | 162 / 2 / 10 | .900 / .931 | 49 / 2 / 7 | .790 / .845 |
| Basketball | 8 / 162 / 4 | .947 / .931 | 5 / 52 / 1 | .929 / .897 |
| Soccer | 10 / 7 / 157 | .918 / .902 | 8 / 2 / 48 | .857 / .828 |

Baseball and Soccer accounted for 20 of the 41 OOF errors and 15 of the 25 external errors between them. To investigate, we decomposed each mistaken OOF prediction into the per-field log-score difference between the chosen and true class. On the ten Baseball-to-Soccer errors, Food (+1.59), Song (+1.25) and Feeling (+1.10) most strongly favored Soccer on average. In the reverse direction, Location (+1.11), Feeling (+1.03) and Music (+0.98) were the largest contributors. On the eight Basketball-to-Baseball errors, Music contributed +2.18 on average. These are descriptions of the mistaken rows, where the fields can reinforce one another.

## 6. Probability quality and conclusion

| Evaluation | Correct | Accuracy (95% respondent bootstrap) | Macro-F1 | NLL | Brier | Mean top probability |
|---|---:|---:|---:|---:|---:|---:|
| Grouped OOF | 481/522 | 92.15% (89.46–94.44%) | 0.922 | 0.275 | 0.125 | 95.54% |
| Locked external validation | 149/174 | 85.63% (79.89–91.38%) | 0.857 | 0.408 | 0.202 | 95.01% |

NLL floors entries at 1e-12 and renormalizes each row. This clipped 137 OOF entries and 33 external entries. Brier uses the original probabilities and sums squared errors over the three classes. Uniform predictions would score 1.099 NLL and 0.667 Brier. The model improves both scores while still assigning excessive confidence. For example, the 423 OOF rows with at least 95% confidence averaged 99.71% confidence and 97.87% accuracy. On external validation the overall confidence–accuracy gap grew to 9.38 percentage points.

The model is a competitive candidate for the team's comparison, especially when song and colour cues are present. Its development estimate was reused for model selection, and the external partition has only 58 respondents. The exported parameters use the original 174 training respondents. The shared protocol reserves the training-plus-validation refit and sealed test evaluation for the team's selected family.

## Reproduction and integration

Run these commands from the method folder with Python, NumPy and Matplotlib installed.

```sh
python train_nb.py
python train_nb.py --validate-locked
```

The first command fits, selects, writes the training finalist and produces the CV figures and logs. The second loads that export and evaluates the existing validation partition. Inference requires only NumPy and the standard library. Pass records from the shared semantic cleaner to `nb_model.predict_proba(rows)`; column order is available from `load_model()[0]["classes"]`. The training script accepts `--data` and `--out` for alternate paths. The team's raw-survey prediction entry point must apply the shared semantic cleaner before calling this module.

The experiments folder includes per-configuration metrics, ordered stage plans, practical-tie comparisons, fold predictions and error attributions. In `grid_predictions.npz`, the axes of `probabilities` follow the configuration order in `cv_results.csv`, the accompanying `row_index`, and the exported class order. The OOF and validation CSVs include IDs for paired respondent-level comparisons.
