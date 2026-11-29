# Sport classification with a one-hidden-layer MLP

The locked MLP correctly classified **150/174 validation responses (86.21%)**. The 95% respondent-bootstrap interval for accuracy was 81.03% to 91.38% (58 validation respondents, 2,000 resamples, bootstrap seed 311).

The selected configuration `M26` uses Structured + Song words (binary, cap 100), 176 input features, 32 ReLU hidden units and three softmax outputs (5,763 trainable parameters). The optimizer used mini-batch SGD with batch size 32, learning rate 0.01 and weights-only L2 coefficient 0.0001. The deployment candidate used seed 42 and 292 epochs.

## What the network learns

For a mini-batch of $m$ survey rows, $X$ contains one feature vector per row and $T$ contains the corresponding one-hot sport labels. The forward pass computes

$$
H=\operatorname{ReLU}(XW_1+b_1),\qquad Z=HW_2+b_2,\qquad P=\operatorname{softmax}(Z).
$$

Softmax acts on each row of logits, after subtracting its maximum for numerical stability. Each row of $P$ gives the estimated conditional probabilities of Baseball, Basketball and Soccer. The predicted sport is the class with maximum probability. The locked model combines 77 structured/status features with 99 Song word indicators. Its hidden units can combine cues, for example a song indicator and a location option. The experiment evaluates prediction quality without identifying particular hidden units with specific interactions.

Training uses the following objective on the fitting rows, with $N$ their number and $y_i$ the true class of row $i$.

$$
J=-\frac1N\sum_{i=1}^N\log P_{i,y_i}
  +\frac{\lambda}{2}\left(\lVert W_1\rVert_F^2+\lVert W_2\rVert_F^2\right).
$$

The first term is mean cross-entropy. Minimizing it alone corresponds to maximizing the product of the model probabilities assigned to the observed labels (conditional MLE under the row-wise likelihood). The L2 term gives the objective a MAP interpretation under independent centred Gaussian weight priors of variance $1/(N\lambda)$ and flat bias priors. Early stopping chooses a finite training duration, so the exported weights approximate a regularized solution. The probability estimates come from a single fitted network.

Backpropagation begins with the logit gradient $D=(P-T)/m$. The second layer uses $H^\top D+\lambda W_2$ for its weight gradient. The first layer receives $G=(DW_2^\top)\odot\mathbf{1}[H>0]$ and uses $X^\top G+\lambda W_1$. Summing $D$ and $G$ down their rows gives the two bias gradients. One update subtracts the learning rate times each gradient. Each epoch shuffles the fitting rows. Central finite differences checked every parameter on a synthetic network both with and without L2 (maximum absolute discrepancy below $2\times10^{-11}$).

## Generalization

| Evaluation | Accuracy | Macro-F1 | NLL | Brier |
| --- | --- | --- | --- | --- |
| Original training, in-sample | 97.70% | 0.9771 | 0.0930 | 0.0432 |
| Original training, pooled out-of-fold (OOF) | 91.95% | 0.9193 | 0.2364 | 0.1296 |
| External validation | 86.21% | 0.8627 | 0.3364 | 0.1914 |

In-sample metrics score the 522 responses used for the full fit. Each OOF prediction comes from an outer fit that excluded its respondent. The OOF scores also informed pipeline selection. External validation uses fresh respondents after configuration lock. NLL uses a probability floor of 1e−12 followed by renormalization. Brier score sums squared probability errors across classes.

Accuracy and macro-F1 describe the predicted labels. NLL and Brier score assess all predicted probabilities, with lower values preferable. A uniform three-class forecast has NLL 1.0986 and Brier score 0.6667. On validation the network improved on both values, although its NLL and Brier were worse than on OOF rows. These scores alone cannot establish calibration.

At seed 42, the difference between in-sample and OOF accuracy was 5.75 percentage points. Validation accuracy was 5.75 points below OOF accuracy.

## Training-only comparisons

Only the 174 original training respondents contributed to this search. Each of five outer folds used preprocessing fit on its own training respondents, including its medians, scales and vocabulary. The search compared 24 initial configurations at seed 42, then 12 feature variants and ablations. Two finalists were evaluated at two additional seeds. The 200 outer-fold evaluations covered 40 configuration–seed pairs. [Stage configurations](results/stage_manifest.json) · [Pooled CV scores](results/cv_results.csv)

The 24 initial configurations used the combined binary representation with a cap of 100 words per text field. The table gives pooled out-of-fold (OOF) accuracy at the selected learning rate 0.01 and seed 42.

| Hidden width / L2 | 0.0001 | 0.001 | 0.01 | 0.1 |
| --- | --- | --- | --- | --- |
| 16 | 90.42% | 90.42% | 90.80% | 90.04% |
| 32 | 91.38% | 91.19% | 91.00% | 89.66% |
| 64 | 91.00% | 91.00% | 90.80% | 90.04% |

**Hidden width.** With L2 fixed at 0.0001 and learning rate 0.01, increasing width from 16 to 32 gained 0.96 percentage points of OOF accuracy. Increasing it again to 64 lost 0.38 points. The median outer-fit accuracy was about 98.6% at every width. Wider layers provided additional parameters, with no monotonic gain in accuracy on held-out respondents.

**L2.** At width 32 and learning rate 0.01, increasing L2 from 0.0001 to 0.1 reduced median outer-fit accuracy from 98.57% to 94.48%, reduced OOF accuracy from 91.38% to 89.66%, and increased OOF NLL from 0.2383 to 0.3978. This simultaneous loss on fitting and held-out data suggests underfitting at the strongest penalty. The intermediate 0.01 penalty achieved slightly lower OOF NLL (0.2344) than 0.0001 despite a lower classification accuracy (91.00%).

**Learning rate.** At width 32 and L2 0.0001, raising the rate from 0.01 to 0.05 brought the median selected epoch down from 223 to 52. OOF accuracy fell from 91.38% to 90.80% and NLL rose from 0.2383 to 0.2417. The rate 0.01 yielded higher accuracy in all 12 matched width–L2 pairs at seed 42. Because each pipeline selected its own epoch, these comparisons include the interaction with early stopping. [Hyperparameter comparisons](figures/hyperparameter_comparisons.pdf)

The matched feature comparisons below use width 32, L2 0.0001, learning rate 0.01, seed 42 and the same five outer folds. Differences are percentage points relative to the ablation parent `M26`. Structured inputs retain field-status indicators. Dropping a field also removes its status indicators.

| ID | Features | Accuracy | Difference (pp) | Macro-F1 | NLL |
| --- | --- | --- | --- | --- | --- |
| M09 | All lexical blocks (binary, cap 100) | 91.38% | -0.57 | 0.9136 | 0.2383 |
| M25 | Structured | 86.78% | -5.17 | 0.8675 | 0.3277 |
| M26 | Structured + Song words (binary, cap 100) | 91.95% | +0.00 | 0.9193 | 0.2364 |
| M27 | All lexical blocks (binary, cap 50) | 90.23% | -1.72 | 0.9020 | 0.2538 |
| M28 | All lexical blocks (binary, cap 200) | 90.80% | -1.15 | 0.9080 | 0.2336 |
| M29 | All lexical blocks (TF–IDF, cap 100) | 90.61% | -1.34 | 0.9059 | 0.2408 |
| M35 | Structured + Song words (binary, cap 100), omit price | 90.80% | -1.15 | 0.9078 | 0.2583 |
| M36 | Structured, entire Song field removed | 85.06% | -6.90 | 0.8500 | 0.3364 |

Adding Song words to structured/status inputs gained 5.17 points. Adding the Food and Feeling word blocks to that combination lost 0.57 points at the same per-field cap of 100. With all three blocks, binary indicators outscored TF–IDF by 0.77 points. Removing Price and its derived indicators cost 1.15 points. Removing the entire Song field cost 6.90 points, including the information carried by its status indicators. These are matched seed-42 differences on the development folds.

## Seed stability

| Finalist | Seed | OOF accuracy | Macro-F1 | NLL | Brier |
| --- | --- | --- | --- | --- | --- |
| M26 | 7 | 91.95% | 0.9194 | 0.2492 | 0.1297 |
| M26 | 42 | 91.95% | 0.9193 | 0.2364 | 0.1296 |
| M26 | 2026 | 90.23% | 0.9021 | 0.2512 | 0.1346 |
| M26 | Mean | 91.38% | 0.9136 | 0.2456 | 0.1313 |
| M31 | 7 | 91.95% | 0.9194 | 0.2466 | 0.1283 |
| M31 | 42 | 91.76% | 0.9173 | 0.2351 | 0.1286 |
| M31 | 2026 | 90.04% | 0.9002 | 0.2483 | 0.1338 |
| M31 | Mean | 91.25% | 0.9123 | 0.2433 | 0.1302 |

Across the three prescribed seeds, selected-pipeline OOF accuracy ranged from 90.23% to 91.95%. Seed 42 was fixed for validation before scoring. M31 has the same architecture and inputs as M26 with L2 increased to 0.001. The mean paired accuracy difference (M31 minus M26) was −0.13 percentage points, with a respondent-bootstrap interval of −0.38 to +0.07. Both entered the practical-tie set. M26 won on mean macro-F1 (0.9136 versus 0.9123). The seed-specific probabilities were scored separately. [Selection comparisons](results/selection_comparisons.csv)

## Optimization and early stopping

Each outer fitting partition reserved 20% of its respondents for stopping, with split seed 2718. The monitored quantity was unpenalized stopping NLL. Training ended after 30 epochs without a cumulative improvement of 1e−4 against the patience reference or at 500 epochs. Each outer fit then restarted from its seed, using all outer fitting respondents and the epoch of minimum inner stopping NLL.

| Outer fold | Selected epoch | OOF accuracy | OOF NLL |
| --- | --- | --- | --- |
| 0 | 344 | 92.38% | 0.2242 |
| 1 | 420 | 90.48% | 0.2722 |
| 2 | 261 | 90.48% | 0.2984 |
| 3 | 292 | 93.33% | 0.2140 |
| 4 | 244 | 93.14% | 0.1712 |

The median selected epoch for seed 42 was 292. The figure shows outer fold 3, selected by median best epoch (ties ordered by fold number). On that fold the stopping NLL fell from 1.0319 at epoch 1 to 0.5012 at epoch 50, then reached its minimum of 0.3033 at epoch 292. By epoch 322, fitting NLL had fallen further (0.1101 to 0.1006) while stopping NLL had risen to 0.3076. This divergence illustrates the late overfitting that determined the stopping epoch. [Epoch history](training_history.csv) · [Fold scores](results/folds.csv) · [Learning curves (PDF)](figures/mlp_learning_curves.pdf)

## Validation errors

| Actual / Predicted | Baseball | Basketball | Soccer |
| --- | --- | --- | --- |
| Baseball | 48 | 2 | 8 |
| Basketball | 4 | 50 | 4 |
| Soccer | 5 | 1 | 52 |

| Sport | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Baseball | 58 | 0.8421 | 0.8276 | 0.8348 |
| Basketball | 58 | 0.9434 | 0.8621 | 0.9009 |
| Soccer | 58 | 0.8125 | 0.8966 | 0.8525 |

24 of 174 rows were misclassified, spanning 21 of 58 respondents. The largest directional error count was 8 (Baseball → Soccer). Together with the five Soccer → Baseball errors, that pair accounted for 13/24 errors. Basketball had the highest precision (50 of 53 predicted Basketball rows correct). Soccer had the highest recall (52 of 58) and the lowest precision (52 of 64). [Validation errors](figures/validation_errors.pdf)

Coverage counts tokens in the retained lexical fields (Song for this MLP) using the frozen vocabulary. Subgroup sizes matter when interpreting the corresponding accuracy.

| Response subset | Rows | Errors | Accuracy |
| --- | --- | --- | --- |
| All twelve answers blank | 2 | 1 | 50.00% |
| Other rows with tokens, zero in vocabulary | 23 | 3 | 86.96% |
| Other rows, at least one token in vocabulary | 107 | 10 | 90.65% |
| Other rows without tokens | 42 | 10 | 76.19% |

Rows with recognized Song tokens had higher accuracy than the 42 nonblank rows without any Song tokens. Among actual Baseball responses, the eight classified as Soccer averaged 0.50 recognized Song tokens, compared with 2.48 among the 48 classified correctly. A weak Song signal is a plausible contributor to that confusion. These descriptive subsets are small, overlap in other features, and cannot isolate the effect of any one answer.

The three most confident validation errors are shown with their original zero-based CSV record indices and all three predicted probabilities.

| Record | Actual | Predicted | Baseball | Basketball | Soccer |
| --- | --- | --- | --- | --- | --- |
| 336 | Soccer | Baseball | 0.9654 | 0.0005 | 0.0341 |
| 176 | Basketball | Baseball | 0.9483 | 0.0412 | 0.0105 |
| 574 | Baseball | Soccer | 0.0329 | 0.0220 | 0.9452 |

Record 336 illustrates the NLL penalty for a confident error. The model gave its true label, Soccer, probability 0.0341, contributing about 3.38 to the sum of negative log probabilities. [Validation predictions](results/validation_predictions.csv)

## Conclusion

The MLP's largest measured feature gain came from adding Song words to the structured inputs. Its seed-42 OOF accuracy matched the tuned linear softmax reference at 91.95%. On external validation the MLP correctly classified 150 rows and the linear reference classified 153. The paired MLP-minus-softmax accuracy difference was −1.72 percentage points (95% respondent-bootstrap interval −5.19 to +1.72). The MLP had slightly lower validation NLL (0.3364 versus 0.3388) and higher Brier score (0.1914 versus 0.1850). The two pipelines used different tuned representations, so the comparison cannot isolate the effect of adding a hidden layer. [Matched comparison with linear softmax regression](results/softmax_comparison.md)

The saved MLP was fitted on all 174 original training respondents. Its validation result is available for the project-wide family comparison. The sealed internal test is reserved for the pipeline selected after that comparison.
