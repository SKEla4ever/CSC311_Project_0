# CSC311 Part 2 — MLP Report Answers

**MLP author: Norris Wang**


## 1. Why did you choose this model for our dataset?

I chose a small MLP because our survey combines numeric ratings, categorical selections, missingness information, and short text responses. A hidden layer can learn combinations of these inputs: for example, a Song word may be more informative when considered together with the respondent's selected setting, music category, or ratings. This provides a plausible reason to investigate a nonlinear classifier, although our completed experiments do not establish that a particular interaction was learned. The shared proposal already identified a compact, regularized MLP as one of the three model families.

The main concern was data size. The original training partition contains 522 rows from 174 respondents, with three related responses per respondent. A large network or a very large vocabulary could fit respondent-specific or rare textual patterns that do not transfer. I therefore used a single hidden layer, a restricted vocabulary, L2 regularization, and a training duration selected using held-out respondents. I also expected difficulty when Song responses were missing, unfamiliar, or otherwise weakly informative. The later error analysis supports this concern as an association, rather than establishing its cause. 

## 2. What were your most important design decisions, and how did you arrive at them?

The shared proposal supplied the basic direction: a small ReLU network with a softmax output, cross-entropy training, L2 regularization, compact text features, and respondent-grouped evaluation. I used that framework and made the MLP-specific choices through the recorded development comparisons. 

The most consequential choice was the input representation. At the same width, regularization coefficient, learning rate, and seed, structured/status features alone achieved 86.78% pooled OOF accuracy. Adding Song binary word indicators increased this to 91.95%. Keeping lexical features from all three text fields instead gave 91.38%. I retained the smaller Structured + Song representation because it provided the strongest observed accuracy in that comparison and kept the representation compact. The 0.57-percentage-point advantage over all text is small, with a paired uncertainty interval including zero; the evidence supports this as a reasonable selection, not a decisive superiority claim. Food and Feeling status indicators remain in the model even though their lexical features are excluded. 

The selected width of 32, L2 coefficient of 0.0001, and learning rate of 0.01 came from the staged search. The saved model's 292 training epochs came from the median of its five seed-42 inner stopping selections. These were empirical choices within the shared design, rather than novel architectural components. My main change in emphasis was to treat representation quality and training discipline as at least as important as increasing network capacity. 

## 3. What does your actual modelling pipeline look like?

The inference pipeline reads the raw survey CSV, applies the frozen shared semantic cleaner and fitted feature transformation, evaluates the network, and returns the class with the highest softmax probability. Respondent IDs are used during development for grouping and vocabulary support counts; they are not predictor features. 

The selected representation has the following components:

- **Numeric inputs:** Ease, Strategy, Injury, Individual, and Price. Price receives a `log1p` transformation. For these five numeric columns, the relevant fitting partition supplies the median used for imputation and the mean and population standard deviation used for standardization after imputation.
- **Categorical and status inputs:** multi-hot categorical options, semantic Colour indicators, and flags that preserve distinctions such as missing, invalid, and explicit-none responses. These binary columns remain 0/1; they are not standardized.
- **Song lexical inputs:** binary word-presence indicators. A word must occur for at least three distinct fitting respondents. Eligible words are ordered by descending document frequency, with lexical tie-breaking, and the vocabulary is capped at 100. In the full training fit, 99 Song words satisfy the conditions. Unknown words at inference do not create new columns.

The resulting saved input has **176 columns: 77 structured/status columns and 99 Song word indicators**. Food and Feeling each retain their missing/invalid/explicit-none indicators. The dimensionality varies across CV folds because each fold learns its own vocabulary. The saved 176-column schema describes the full-training artifact. 

The forward pass, gradients, optimizer, and model serialization use custom NumPy code; pandas handles tabular data. Prediction uses the saved preprocessing and weights, with the class order Baseball, Basketball, Soccer. This keeps the model's mathematics and inference dependencies explicit. 

## 4. How did you tune the model, and what evidence supports the selected configuration?

The search was staged, with the stages recorded before their evaluation. The initial grid used all three text fields with binary lexical features and a per-field vocabulary cap of 100. It evaluated:

| Choice | Values evaluated |
|---|---|
| Hidden width | 16, 32, 64 |
| L2 coefficient | 0.0001, 0.001, 0.01, 0.1 |
| Learning rate | 0.01, 0.05 |

This produced 24 configurations. Two initial finalists then received five representation follow-ups each: structured/status only, Structured + Song, all-text binary with cap 50, all-text binary with cap 200, and all-text TF-IDF with cap 100. Two further ablations removed Price or Song from the selected parent pipeline. There were **36 distinct configurations**, followed by four additional seed runs for two finalists, giving **40 CV runs and 200 outer-fold evaluations**. Each outer-fold evaluation also involves inner stopping and a fresh refit, so 200 is not the total number of network training calls. 

The initial grid and follow-ups used seed 42. Finalists M26 and M31 were also evaluated with seeds 7 and 2026. Selection first identified an accuracy leader. A candidate entered the practical-tie set if its accuracy was within one percentage point and the paired respondent-bootstrap 95% interval for its difference included zero. Within that set, the rule preferred macro-F1, then smaller serialized artifact size, then lower NLL, then candidate order. The bootstrap used 2,000 respondent resamples. 

M26 and M31 use the same width, learning rate, and Song representation, with L2 coefficients 0.0001 and 0.001 respectively. Across the three seeds, M26 achieved 91.38% mean OOF accuracy and 0.9136 mean macro-F1; M31 achieved 91.25% and 0.9123. Both were practical ties, and M26 was selected by macro-F1. M31 had slightly better mean NLL and Brier score. Thus the final choice reflects the recorded selection priorities; it does not establish that M26 is uniformly better. 

## 5. How did you evaluate the model and keep the comparisons reliable?

The original split contains 174 training respondents, 58 validation respondents, and 58 reserved internal-test respondents, corresponding to 522, 174, and 174 rows. The training partition uses a fixed five-fold respondent-grouped CV manifest. All three responses from a respondent stay together, reducing leakage from related responses appearing on both sides of an evaluation split. The outer evaluation folds contain 105, 105, 105, 105, and 102 rows. 

Within each outer fold, a separate respondent-grouped inner stopping set selects the training duration. Its preprocessing is learned only from the inner update partition. After the epoch count is selected, the inner weights are discarded; preprocessing is refitted on all outer-fit respondents, and a newly initialized network is trained for that fixed duration before scoring the excluded outer respondents. The outer evaluation rows therefore supply neither fitted preprocessing statistics nor the stopping criterion for that run. Section 12 gives the exact stopping rule. 

After M26 was locked as the MLP family finalist, the saved procedure fitted it on the original 522 training rows and evaluated the existing 174-row validation partition. That validation partition was not used to select the saved epoch count. The reserved internal test is outside the evidence used in these answers. 
There are still limits to the separation. We repeatedly used the same OOF results to compare configurations and choose representations, and the shared deterministic cleaning rules were informed by exploration of the original training data. The OOF score is therefore development evidence subject to selection optimism. This procedure uses inner stopping within grouped CV; it is not fully nested CV for the entire model-selection process. Respondent bootstrap intervals preserve the three-row grouping, but condition on the saved predictions and do not capture all uncertainty from tuning and training. 

## 6. What results best describe your model's performance, and why are those metrics useful?

The main recorded results are:

| Evaluation setting | Accuracy | Macro-F1 | NLL | Brier |
|---|---:|---:|---:|---:|
| Full-training fit, 522 rows, seed 42 | 97.70% | 0.9771 | 0.0930 | 0.0432 |
| Pooled OOF, 522 rows, seed 42 | 91.95% | 0.9193 | 0.2364 | 0.1296 |
| Mean OOF metric across seeds 42, 7, 2026 | 91.38% | 0.9136 | 0.2456 | 0.1313 |
| Existing validation, 174 rows, saved seed-42 fit | 86.21% | 0.8627 | 0.3364 | 0.1914 |

Sources: [configuration and full-fit metrics][config]; [CV results][cv]; [validation predictions][validation-predictions].

The seed-42 OOF accuracy is **480/522**, while validation accuracy is **150/174**. OOF metrics are calculated from predictions pooled across all held-out folds, rather than an unweighted average of fold scores. The three-seed row averages the three separately computed metrics; it is not an ensemble of the three models. In particular, **91.95% is the seed-42 OOF result, and 91.38% is the three-seed mean**. [CV results][cv]; [fold results][folds].

Accuracy measures correct class decisions. Macro-F1 gives each class equal weight and summarizes class-specific precision and recall. NLL assesses the probability assigned to the true class and strongly penalizes confident mistakes. The implemented multiclass Brier score is

\[
\operatorname{Brier}=\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{3}(p_{ik}-\mathbf{1}\{y_i=k\})^2,
\]

with no additional division by three. NLL and Brier are lower-is-better probability scores; neither alone establishes calibration. [Metric implementation][model].

The training–OOF and OOF–validation accuracy gaps are each about 5.75 percentage points. These gaps are compatible with overfitting, repeated development selection, and variation between respondent samples; the available results cannot assign the gaps to one cause. The recorded respondent-bootstrap 95% interval for validation accuracy is approximately **81.03%–91.38%**. It describes uncertainty from resampling the observed validation respondents, rather than guaranteeing performance on a future cohort. [Configuration][config]; [recorded analysis][analysis].

## 7. What were the most informative experimental findings and error patterns?

The strongest representation finding was the usefulness of Song lexical information. The following comparisons hold width 32, L2 0.0001, learning rate 0.01, seed 42, and the outer folds fixed. Each variant selects its own training duration through the same stopping procedure.

| Representation or ablation | Pooled OOF accuracy | NLL |
|---|---:|---:|
| Structured/status only, M25 | 86.78% | 0.3277 |
| Structured + Song binary, M26 | 91.95% | 0.2364 |
| Structured + all binary text, M09 | 91.38% | 0.2383 |
| Structured + all TF-IDF text, M29 | 90.61% | 0.2408 |
| M26 with the Price field removed, M35 | 90.80% | 0.2583 |
| M26 with the entire Song field removed, M36 | 85.06% | 0.3364 |

Source: [CV results][cv].

Adding Song words to structured/status features improved accuracy by 5.17 percentage points. Removing the entire Song field from M26 reduced accuracy by 6.90 points. These are different comparisons: M25 retains Song status flags, whereas M36 removes those flags as well as the lexical features. The Price removal produced a smaller 1.15-point decrease, with its recorded paired interval including zero. For binary versus TF-IDF, the appropriate comparison is M09 versus M29, where the text fields and cap remain fixed; binary was ahead by 0.77 points. [CV results][cv]; [selection comparisons][comparisons]; [feature implementation][features].

The validation confusion matrix is:

| Actual / Predicted | Baseball | Basketball | Soccer |
|---|---:|---:|---:|
| Baseball | 48 | 2 | 8 |
| Basketball | 4 | 50 | 4 |
| Soccer | 5 | 1 | 52 |

Baseball and Soccer account for 13 of the 24 errors between them, and Baseball → Soccer is the largest directed confusion. Baseball has the lowest validation recall, 48/58 = 82.76%. This differs from pooled OOF, where Soccer has the most errors, so I would avoid treating one class ordering as a stable property of the model. [Configuration][config]; [CV results][cv].

Song coverage is also associated with errors. Validation accuracy is 97/107 = 90.65% when at least one retained Song word is present, versus 53/67 = 79.10% when none is present. The subset with zero Song text tokens has accuracy 33/44 = 75.00%. These overlapping groups are descriptive, and lack of Song evidence can coincide with other response weaknesses. Five of the 24 wrong predictions nevertheless have maximum predicted probability at least 0.9, showing that strong confidence can accompany an incorrect decision. [Validation predictions][validation-predictions].

## 8. What are the main limitations of your model and the evidence collected so far?

The training set contains only 174 respondent groups, while the saved network has 5,763 parameters. Regularization, compact features, and grouped evaluation help manage this setting, but they do not remove uncertainty about new respondents. Binary word features also discard word order and ignore vocabulary items unseen during fitting, so changes in Song associations can affect generalization. [Configuration][config]; [feature implementation][features].

Several conclusions should remain qualified. The selected OOF scores were reused for development; the three seeds provide only a small stability check; and a small numerical advantage over another pipeline does not establish a general advantage. The completed grid contains no real-data L2 = 0 control and no matched no-early-stopping control. It therefore does not quantify the benefit of adding either mechanism. A supplementary softmax comparison note exists, but the pinned MLP package lacks its accompanying executable and per-row baseline predictions, and its selected representation differs. The available evidence does not establish a controlled, same-representation benefit from the hidden layer. [CV results][cv]; [experiment manifest][manifest]; [supplementary softmax note][softmax-note].

If I could make one further improvement, I would prioritize robustness when Song lexical evidence is unavailable. One concrete, untested proposal is to randomly mask the Song lexical block for a small fraction of training examples, while preserving the structured inputs and their status information. I would compare the unchanged model and a prespecified small set of masking rates using the original training partition's grouped CV, checking overall accuracy/NLL and performance with and without known Song words. Because the validation errors have already been examined, I would not describe further choices informed by them as independently validated. Any improvement would remain development evidence until assessed on fresh, untouched respondents.

## 9. What did you personally contribute, and what was your most important lesson learned?

I was responsible for data cleaning/transforming strategy, constructed the specific plan for diffent kinds of models. And for the model implementation, I was responsible for the MLP component: directing its model-specific design and experiment workflow, reviewing the implementation and saved results, and preparing the analysis for the report. This work built on the team's shared proposal and semantic preprocessing, and used AI assistance for implementation and analysis; the recorded configuration, numerical checks, and experiment artifacts provide the evidence for the resulting claims. [Shared proposal][proposal]; [model implementation][model]; [configuration][config]; [recorded analysis][analysis].

My most important lesson was that effective model development depends on the representation and the evaluation procedure, not just the network's capacity. The Song comparisons provided a clearer practical insight than simply increasing width, and separating stopping data from outer evaluation data made the accuracy estimates easier to interpret. I also learned to keep a probabilistic explanation of the objective separate from an empirical claim that regularization improved results: the latter needs an appropriate control.

## 10. Why did you choose this architecture and capacity?

The saved network is

\[
176\text{ inputs}\ \longrightarrow\ 32\text{ ReLU units}\ \longrightarrow\ 3\text{ softmax outputs}.
\]

For a batch represented by rows of \(X\),

\[
H=\operatorname{ReLU}(XW_1+b_1),\qquad
Z=HW_2+b_2,\qquad P=\operatorname{softmax}(Z).
\]

Its dimensions are \(W_1\in\mathbb{R}^{176\times32}\), \(b_1\in\mathbb{R}^{32}\), \(W_2\in\mathbb{R}^{32\times3}\), and \(b_2\in\mathbb{R}^{3}\). This gives

\[
176\cdot32+32+32\cdot3+3=\boxed{5,763}
\]

trainable parameters. The 176-input count applies to the final full-training representation; fold-specific vocabularies give different input counts during CV. [Configuration][config]; [model implementation][model]; [fold results][folds].

A single hidden layer gives the model nonlinear feature combinations while keeping the architecture manageable for this small dataset. ReLU provides the hidden nonlinearity; softmax supplies a normalized probability vector over Baseball, Basketball, and Soccer. Widths 16, 32, and 64 were evaluated, and the selected width 32 balanced the observed development performance and capacity. Depth was fixed: the experiments do not establish that one hidden layer outperforms deeper alternatives. Section 13 gives the controlled width comparison. [Model implementation][model]; [CV results][cv]; [course MLP notes][mlp-notes].

## 11. What exact objective did you optimize, and how do you interpret it probabilistically?

For a fitting set of \(N\) rows, the objective implemented by the gradients is

\[
J(\theta)
=-\frac{1}{N}\sum_{i=1}^{N}\log p_\theta(y_i\mid x_i)
+\frac{\lambda}{2}\left(\|W_1\|_F^2+\|W_2\|_F^2\right),
\qquad \lambda=10^{-4}.
\]

The first term is **mean multiclass cross-entropy**, equivalently mean conditional NLL for one-hot labels. L2 applies to \(W_1\) and \(W_2\), with **no penalty on biases**. A mini-batch of size \(m\) starts backpropagation with \((P-T)/m\); the weight gradients add \(\lambda W_1\) and \(\lambda W_2\). [Model implementation][model]; [course softmax notes][softmax-notes].

Under the working conditional factorization

\[
L(\theta)=\prod_{i=1}^{N}p_\theta(y_i\mid x_i),
\]

minimizing cross-entropy without a penalty is equivalent to maximizing the conditional likelihood. Thus MLE is already the interpretation of unregularized cross-entropy training, rather than a separate procedure added after fitting. The factorization treats rows as conditionally independent for the loss; related responses from the same respondent motivate the grouped evaluation and uncertainty procedure.

For independent zero-mean Gaussian priors on the penalized weights with variance \(\sigma_W^2\), the negative log prior contributes \(\|W\|_2^2/(2\sigma_W^2)\). Dividing the negative log posterior by \(N\) matches the implemented mean-loss convention when

\[
\boxed{\lambda=\frac{1}{N\sigma_W^2}}.
\]

This gives a **MAP-style interpretation for the regularized weight objective**, with biases left unpenalized. Finite SGD and a selected training duration do not establish that the exported parameters attain an exact MAP optimum. [Course probabilistic modelling notes][probabilistic-notes]; [model implementation][model].

The softmax output \(p_{\hat\theta}(y\mid x)\) is a class-probability prediction at one fitted parameter vector. We do not infer or integrate a distribution over weights, so these probabilities are not a posterior over model parameters. Finally, the grid tested only positive L2 coefficients: the interpretation above does not prove that introducing a Gaussian-prior penalty improved accuracy relative to pure MLE. A matched real-data \(\lambda=0\) comparison would be needed for that claim. [Experiment manifest][manifest]; [CV results][cv].

## 12. How did you train the network, and why did you choose that procedure?

Training uses float64 NumPy arrays and plain mini-batch SGD, with batch size 32, a fresh shuffle each epoch, and a constant learning rate of 0.01 for M26. There is no momentum or learning-rate schedule. The first-layer weights are sampled with variance \(2/D\), where \(D\) is the current input dimension; the output-layer weights use variance \(1/H\), where \(H\) is the hidden width. Both bias vectors start at zero. Softmax and NLL calculations use numerically stable shifted logits/log-sum-exp. This setup keeps the optimizer simple and the relationship to the derived gradients transparent. [Model implementation][model].

Within each outer CV fold, the stopping procedure is:

1. Reserve a respondent-grouped inner stopping partition containing \(\lceil0.2\times\text{outer-fit respondent count}\rceil\) respondents, using split seed 2718.
2. Fit preprocessing on the remaining inner update respondents, and train for at most 500 epochs.
3. Monitor **unpenalized mean NLL on the inner stopping set**. Use patience 30, resetting the patience reference after an improvement of at least \(10^{-4}\).
4. Select the epoch attaining the absolute minimum stopping NLL in the observed history, including improvements too small to reset patience.
5. Discard the inner weights, refit preprocessing on all outer-fit respondents, initialize a fresh model, and train it for exactly the selected number of epochs before outer evaluation.

Sources: [data workflow][data]; [training implementation][training]; [model implementation][model].

For M26 at seed 42, the five selected epoch counts are **344, 420, 261, 292, and 244**, whose median is **292**. The saved full-training model is a fresh seed-42 fit on all 522 original training rows for those 292 epochs, using preprocessing fitted on those rows. This lets the final candidate use the full original training partition while choosing duration from the development stopping procedure. [Fold results][folds]; [configuration][config].

All initial candidates used seed 42, with seeds 7 and 2026 added for the finalists. The recorded verification metadata includes central finite-difference gradient checks with maximum absolute error about \(1.97\times10^{-11}\), together with softmax stability and separable-toy-fit checks. These verify aspects of the saved implementation; they are separate from the real-data performance evidence. [Configuration][config]; [model implementation][model].

## 13. What did the experiments reveal about the MLP's strengths and weaknesses?

**Width:** In the initial all-text binary comparison with cap 100, L2 0.0001, learning rate 0.01, and seed 42 fixed, widths 16, 32, and 64 achieved 90.42%, 91.38%, and 91.00% OOF accuracy. Width 32 was best in this comparison, but there is no monotonic improvement from greater capacity and no proof that every wider model overfits. [CV results][cv].

**Regularization and learning rate:** Keeping the same representation, width 32, learning rate 0.01, and seed fixed, L2 values 0.0001, 0.001, 0.01, and 0.1 gave accuracies of 91.38%, 91.19%, 91.00%, and 89.66%. The largest penalty performed worse, while L2 0.01 had slightly better NLL than 0.0001, illustrating different preferences under accuracy and probability loss. Across all 12 matched initial-grid width/L2 pairs, learning rate 0.01 achieved higher OOF accuracy than 0.05. This supports 0.01 within the tested procedure; it does not show that 0.05 numerically diverged. [CV results][cv].

**Training curves:** The recorded analysis of representative outer fold 3 shows minimum inner stopping NLL 0.3033 at epoch 292. From epoch 292 to 322, inner training NLL fell from 0.1101 to 0.1006 while stopping NLL rose to 0.3076. This is evidence of late divergence between training fit and held-out probability loss, and it motivates the stopping rule. These are inner update/stopping curves, not outer evaluation curves or the final full-training fit's curve. No matched experiment measures the gain from early stopping itself. [Recorded analysis][analysis]; [learning-curve figure][learning-figure]; [training implementation][training].

**Seed sensitivity:** M26 obtained 91.95%, 91.95%, and 90.23% OOF accuracy at seeds 42, 7, and 2026. The 1.72-percentage-point range shows that initialization and training order matter enough to contextualize tiny differences between configurations. Three seeds provide a limited sensitivity check, rather than a precise characterization of training variability. [CV results][cv].

**Probability quality and overall interpretation:** Adding Song words improved both label metrics and NLL/Brier in the matched development comparison. Validation nevertheless contains confidently wrong predictions, and its NLL/Brier are worse than the OOF values. We did not establish calibration or evaluate a calibration correction. Overall, the results support a compact MLP as a useful model for these features, with Song representation and disciplined evaluation as the clearest findings. They provide weaker support for claims that more capacity, a particular positive L2 value, or nonlinearity itself is the main source of the observed performance. [CV results][cv]; [validation predictions][validation-predictions]; [configuration][config].

## Evidence references

All repository links below are pinned to the same commit. The full answer set is source material for consolidation; the final report should select the findings that support its limited Method and Results space.

- [Shared project proposal][proposal]
- [MLP configuration, metrics, and verification metadata][config]
- [MLP mathematical and implementation analysis][analysis]
- [Neural-network implementation][model], [training workflow][training], [inner/outer data workflow][data], and [selection rule][selection]
- [Feature transformation][features], [saved preprocessor][preprocessor], [partition construction][partitions], and [prediction interface][prediction]
- [Stage manifest][manifest], [CV results][cv], [per-fold results][folds], and [selection comparisons][comparisons]
- [Validation probabilities and predictions][validation-predictions]
- [Learning curves][learning-figure], [hyperparameter comparison figure][hyperparameter-figure], and [validation-error figure][validation-figure]
- [Supplementary softmax comparison note][softmax-note], subject to the provenance limitation described in Section 8
- Official CSC311 notes: [MLP][mlp-notes], [softmax and cross-entropy][softmax-notes], and [probabilistic modelling, MLE, and MAP][probabilistic-notes]

[commit]: https://github.com/SKEla4ever/CSC311_Project_0/tree/9a7864331f15347feae99058df29dd21bba0b8a6
[proposal]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/proposal_final_V0.md
[config]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/mlp_config.json
[analysis]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/mlp_analysis.md
[model]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/mlp_model.py
[training]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/train_mlp.py
[data]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/mlp_data.py
[selection]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/mlp_selection.py
[features]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/features.py
[preprocessor]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/mlp_preprocessor.json
[partitions]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/partitions.py
[prediction]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/pred.py
[manifest]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/results/stage_manifest.json
[cv]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/results/cv_results.csv
[folds]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/results/folds.csv
[comparisons]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/results/selection_comparisons.csv
[validation-predictions]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/results/validation_predictions.csv
[softmax-note]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/results/softmax_comparison.md
[learning-figure]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/figures/mlp_learning_curves.pdf
[hyperparameter-figure]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/figures/hyperparameter_comparisons.pdf
[validation-figure]: https://github.com/SKEla4ever/CSC311_Project_0/blob/9a7864331f15347feae99058df29dd21bba0b8a6/method%282%29MLP/figures/validation_errors.pdf
[mlp-notes]: https://www.teach.cs.toronto.edu/~csc311notes/neural_networks/multi_layer_perceptron.html
[softmax-notes]: https://www.teach.cs.toronto.edu/~csc311notes/linear_classification/softmax_regression.html
[probabilistic-notes]: https://www.teach.cs.toronto.edu/~csc311notes/probabilistic_modelling/probabilistic_modeling_intro.html
