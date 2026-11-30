# CSC311 Part 2 — Random Forest Report Questions

These questions are prompts for your model's contribution to the final report. Discuss them in whatever order and format best explains your work, drawing on experiments you actually completed. Where useful, refer to existing code, figures, or results, and distinguish observations from explanations or untested ideas.

## Questions for every model author

1. **Why did you choose this model for our dataset?** Which properties of the survey responses made it a promising choice, what patterns did you expect it to capture, and where did you expect it to struggle?

    Random Forest suits this survey because the answers come in very different forms and a few of them point strongly to one sport: orange in Colour points to Basketball, and "waka" in Song points to Soccer. A decision tree can use ratings, a price, tick-box options and word columns as they are, with no scaling, and it asks one question after another, so it can combine clues such as "indoor facility and orange". One tree fitted on 174 respondents would change a lot from sample to sample, so the proposal specified 200 trees whose answers are averaged. We expected the forest to do well on the tick-box fields and to struggle with text, because most words appear in only a few answers. We also expected its probabilities to be rough.

2. **What were your most important design decisions, and how did you arrive at them?** Which choices came from the shared proposal, which did you develop or change yourself, and what alternatives did you consider? Explain why you kept the current choices and whether the results changed your initial thinking.

    The proposal fixed the frame, and four decisions were ours. From the proposal came 200 trees, entropy splits, bootstrap sampling, no class weights, the 24-setting grid, the grouped folds, the selection rule and the three seeds. Our additions were:

    1. Rebuilding the feature table from the cleaned CSV, so that we could test 200 words per text field (the shared matrices stop at 100) and score the validation rows. At 100 words it must match the shared table exactly, or the script stops.
    2. Exporting the forest as plain arrays that NumPy can walk, because the prediction script may not import scikit-learn. Every fit is checked against scikit-learn's probabilities to within 1e-9.
    3. Testing half and double √D features per split, because √D was the smallest value in the grid and won all 12 matched comparisons.
    4. Measuring importance per survey field on held-out rows, not per column.

    The alternatives we rejected are in answer 4. The results changed our thinking: we expected depth and leaf size to matter most, but the number of features tried per split mattered far more.

3. **What does your actual modelling pipeline look like?** Explain which inputs you used, how you represented and processed them, and how the model was fitted. Which preprocessing choices were particularly important for your model, and did you depart from the shared pipeline? Mention the libraries or custom code that materially shaped your implementation.

    The model uses all 12 survey questions, turned into 420 columns. The shared cleaner first gives each raw answer a cleaned value and a status such as answered, missing or invalid.

    | Survey fields | Columns |
    |---|---|
    | Ease, Strategy, Injury, Individual Brilliance | The rating (training median if unanswered) and an unanswered flag |
    | Ticket Price | log(1 + amount) (median if unanswered), with flags for unanswered, range, upper bound, foreign currency, no stated currency and zero |
    | Location, Season, Music, Colour | A yes/no column per known option, a flag for an unseen option, and status flags |
    | Food, Song, Feeling | A yes/no column per kept word, and status flags |

    A word is kept if at least three respondents used it, up to the 200 most widely used per field. That gives 100 Food, 99 Song and 144 Feeling words, plus 77 columns for the structured values and flags. Medians, option lists and word lists come only from the rows being fitted, and nothing is scaled. The status flags let a tree tell a blank answer from a filled-in median; we did not test the model without them.

    The only departure from the shared pipeline is the 200-word cap. We fit with scikit-learn's `RandomForestClassifier` (version 1.9.1) and predict with our own NumPy code. Metrics and selection use the same functions as the Naive Bayes runner, so the two models' numbers are comparable. [Training script](../method%281%29RF/train_rf.py) · [Feature and prediction code](../method%281%29RF/rf_model.py)

4. **How did you tune the model, and what evidence supports the selected configuration?** Which hyperparameters and representation choices did you actually vary, what values or ranges did you explore, and why? Explain your search strategy, selection metric, and what you learned from the alternatives, including unsuccessful or inconclusive trials.

    We tuned in five stages and ranked by pooled out-of-fold (OOF) accuracy. The winner uses **depth 12, leaf size 1, √D features per split (20 of 420) and a 200-word cap**, at 91.95%. Each stage's list of settings was saved before any of its scores existed.

    1. Grid, 24 settings: depth {4, 8, 12, no limit} × leaf size {1, 3, 8} × features per split {√D, D/2}, with 100 words per text field.
    2. Text, 8 more: for the best two grid settings, structured inputs only, structured plus Song words, and all text at 50 and 200 words.
    3. Removing a field, 2 more: the leader without Price, and without Song.
    4. Features per split, 2 more: half of √D and double √D.
    5. Seeds: the best two pipelines again with seeds 7 and 2026.

    That is 36 different pipelines and 40 runs. Candidates within one percentage point of the leader counted as tied if the 95% respondent-bootstrap interval for the difference included zero, and ties were broken by macro-F1, then model size, then NLL.

    Features per split was the one setting that clearly mattered: D/2 scored 3.3 points below √D, and half and double √D did not beat it either (91.57% and 90.80%). Two choices were inconclusive. Depth 12 beat no limit by a single row. The 100-word and 200-word caps both scored 91.95% with seed 42 and averaged 91.51% and 91.76% over three seeds (interval for the difference −0.38 to +0.83 points), so the cap was decided by the macro-F1 tie-break, not by a real accuracy gap. [All runs](../method%281%29RF/experiments/cv_results.csv) · [Tie decisions](../method%281%29RF/experiments/selection.json)

5. **How did you evaluate the model and keep the comparisons reliable?** Explain the respondent-grouped splits or CV folds you used, where preprocessing was fitted, and how fitting, tuning, early stopping, and evaluation were separated. Were any scores used repeatedly to revise the model, and how does that affect your interpretation? Discuss the existing development procedure; answering this question does not require accessing the reserved internal test.

    Every comparison used respondent-grouped folds of the original training split (522 rows from 174 people), and validation was scored once, after the model was locked. Each person answered for all three sports, so the five shared folds hold out whole respondents; otherwise one person's answers could sit on both sides. In each fold the medians, option lists and word lists were built from the fitting respondents only, and the forest was scored on the held-out respondents. Pooling the folds gives one OOF prediction per training row. Forests have no early stopping. We did not use out-of-bag accuracy, because bootstrap sampling draws rows, so a tree could have seen the same person's other two rows.

    The same OOF scores were reused to compare all 36 pipelines, and stage 4 was added after we had seen the grid. So 91.95% is the best of many tries and is probably a little high. The shared cleaning rules were also written after looking at the training split. The 58 validation respondents took no part in any choice, and the internal test file was not opened.

6. **What results best describe your model's performance, and why are those metrics useful?** Report the available Accuracy and at least one additional metric, identifying the evaluation setting and aggregation method. What do training, CV/OOF, and any already available validation results tell you? Which existing results files or figures support your conclusions?

    | Evaluation | Correct | Accuracy | Macro-F1 | NLL | Brier |
    |---|---:|---:|---:|---:|---:|
    | Exported model on its own training rows | 517/522 | 99.04% | 0.990 | 0.228 | 0.085 |
    | Pooled predictions from five held-out folds, seed 42 | 480/522 | 91.95% | 0.919 | 0.405 | 0.200 |
    | Locked model on external validation | 156/174 | 89.66% | 0.897 | 0.456 | 0.231 |

    Validation is the fairest estimate, because those 58 people played no part in tuning: 89.66%, with a 95% respondent-bootstrap interval of 84.48–94.25%. The OOF score is 91.95% (interval 89.46–94.25%), or 91.76% averaged over three seeds, and the two-point drop to validation is well inside the validation interval. The first row shows that the trees nearly memorise their own data, so it says little about new people.

    Accuracy counts correct sport labels, macro-F1 weights the three sports equally so a weak one cannot hide, and NLL and Brier judge the probabilities (lower is better). [Training-row metrics](../method%281%29RF/experiments/training.json) · [OOF predictions](../method%281%29RF/experiments/oof_predictions.csv) · [Validation metrics](../method%281%29RF/experiments/validation.json) · [Grid figure](../method%281%29RF/figures/grid.png)

7. **What were the most informative experimental findings and error patterns?** Which classes or response types were difficult, and what evidence supports your explanation? Discuss any completed ablations, feature analyses, learning curves, or seed comparisons that changed your understanding. When comparing variants, explain what changed and what was kept fixed.

    Soccer is the hard sport, and the rows the forest misses are the ones without Soccer's usual clues. Soccer accounts for 25 of the 42 OOF errors and 10 of the 18 validation errors, mostly predicted as Baseball. A Soccer prediction is rarely wrong (OOF precision 0.96), but the forest misses Soccer rows (recall 0.86). Recall was 85.6%, 85.1% and 86.2% across the three seeds, so this is not a seed effect.

    Of the 149 Soccer rows classified correctly, 59% mention "waka" in Song, 61% chose green and 48% chose Latin music. Of the 25 missed rows, 0%, 0% and 4% did, and 48% of them chose blue, which 54% of correctly classified Baseball rows chose. These are counts from the OOF predictions. That the missing clues cause the errors is our reading of them.

    Blank answers also hurt. Accuracy was 93.0% on the 430 rows with a Song answer and 87.0% on the 92 without one. It was 66.7% when no text field was answered, though that group has only nine rows. [Error clues](../method%281%29RF/experiments/error_clues.csv) · [Error groups](../method%281%29RF/experiments/error_groups.csv)

8. **What are the main limitations of your model and the evidence collected so far?** Which conclusions are well supported, which remain tentative, and what might change for unseen respondents? If you could make one further improvement, what would you prioritize, why, and how would you evaluate it using development data?

    The main limits are a small validation set and a test population that differs from the training one. Three conclusions are well supported: the forest relies mainly on Song, Colour, Location and Music; √D features per split gives the best accuracy; and Soccer is the weak sport on every seed and on validation. The accuracy for new people is tentative, because validation has only 58 respondents and its interval spans ten points.

    The official test answers come from TAs and instructors, not students. The forest's strongest Soccer clue is a single song, "waka". If another group names different songs, that clue weakens.

    The one improvement we would prioritise is fixing the forest's cautious probabilities (answer 13), which we have not tested. The idea is to raise each probability to a power above one and rescale so the three sum to one, which sharpens them without changing which sport comes first. We would fit the power inside each outer training fold from inner grouped OOF predictions, and compare NLL and Brier on the outer held-out respondents. It matters because the team's equal-weight ensemble averages the three models' probabilities, and an under-confident model counts for less there than its accuracy deserves.

9. **What did you personally contribute, and what was your most important lesson learned?** Which parts of the design, implementation, experiments, or analysis were your work, and which sources, external code, or tools influenced it?

    My responsibility was the Random Forest part of the project. I started from the team's proposal, the shared cleaned data and the respondent folds. I used Claude Code, an AI coding assistant, to write the training and prediction code, run the experiments, export the model, and help analyse and write up the results. My most important lesson was that small differences between settings are mostly noise. Changing only the random seed moved the score by two rows and changed 2–3% of the individual predictions. That is as large as the gap between several of the settings we compared. Checking intervals and tie rules, not only the top number, kept us from reading too much into those gaps. [RF implementation and analysis](../method%281%29RF/rf_analysis.md)

## Additional questions for the Random Forest author

10. **How does your forest learn and combine its predictions?** Describe the split criterion, bootstrap or sampling strategy, feature sampling, number of trees, and the way tree outputs are combined into class probabilities and labels. Why were these choices appropriate here?

    The forest averages the class probabilities of 200 trees, and each tree is made different from the others on purpose. A tree is grown on a bootstrap sample: 522 rows drawn with replacement from the 522 fitting rows, so about a third are left out. At every node it looks at a random 20 of the 420 columns and picks the yes/no question that lowers entropy the most, that is, the split that leaves the two groups least mixed by sport. A branch stops at depth 12 or when its rows all share one sport, and each leaf stores how many training rows of each sport reached it.

    To predict, a row is passed down all 200 trees. Each tree reports its leaf's shares of the three sports, the forest averages them, and the sport with the highest average is the label. This is an average of probabilities, not one vote per tree.

    Resampling the rows and limiting the columns make the trees differ, so their mistakes partly cancel when averaged. The sports have 174 training rows each, so no class weights are needed.

11. **What did the depth and minimum-leaf-size experiments reveal about model complexity?** How did the settings affect training and held-out performance, what evidence suggested underfitting or overfitting, and why did you choose the final configuration?

    Deeper trees fit the training rows almost perfectly, yet held-out accuracy kept rising until depth 12 and then levelled off. The table shows OOF accuracy with √D features, 100 words and seed 42. Accuracy on the rows each forest was fitted on is in parentheses.

    | Maximum depth | Leaf size 1 | Leaf size 3 | Leaf size 8 |
    |---|---:|---:|---:|
    | 4 | 89.66% (91.81%) | 88.89% (90.90%) | 88.70% (90.47%) |
    | 8 | 90.61% (97.18%) | 90.42% (94.40%) | 89.85% (92.15%) |
    | 12 | **91.95%** (99.19%) | 91.00% (95.79%) | 89.66% (92.15%) |
    | No limit | 91.76% (99.43%) | 91.38% (95.74%) | 89.66% (92.15%) |

    Shallow trees underfit: at depth 4 both numbers are low, and letting trees grow raises both. With leaf size 1 the gap between the two grows from 2.2 points at depth 4 to 7.7 with no limit, but OOF accuracy does not fall. This is consistent with averaging 200 different trees cancelling much of what each one memorises, although the experiment does not isolate that effect. Larger leaves close the gap the wrong way: leaf size 8 at depth 12 narrows it to 2.5 points only by lowering both numbers.

    We chose depth 12 with leaf size 1 because it had the highest OOF accuracy. It beat no limit by one row, which is within seed noise, and its model file is a third smaller (510,545 against 769,105 bytes). [Grid figure](../method%281%29RF/figures/grid.png)

12. **What did you learn about the relative value of structured and text features?** Which fields appeared most useful, how did you assess their importance, and what are the limitations of that interpretation? If you used permutation importance or an ablation, explain the evaluation setting and what was varied together.

    Text adds about four points over the structured answers, and almost all of that comes from Song. We measured this in two ways.

    First, we retrained with different inputs, keeping depth 12, leaf size 1, √D, 100 words, seed 42 and the folds fixed. Structured columns alone gave 87.93%, adding Song words gave 91.57%, and adding Food and Feeling words too gave 91.95%. Those last two fields add two correct rows but make NLL worse (0.360 to 0.402). Removing the whole Song field costs 2.5 points, and removing Price costs 1.3.

    Second, we shuffled one field at a time on held-out rows. For each fold, all of a field's columns (its options or words and its status flags) were shuffled together and re-scored with that fold's forest, 30 times per field. Shuffling Song cost 14.5 points of accuracy, Colour 11.9, Location 5.5 and Music 3.7; each of the other eight fields cost 1.4 or less.

    Three limits apply. Shuffling is not removing: a forest retrained without Song loses only 2.5 points, not 14.5, because it falls back on Colour, Location and Music. A shuffled row pairs one person's Song with another person's other answers, which can be unrealistic. And the spread over the 30 repeats (about one point or less) reflects the shuffling, not different respondents. The forest's built-in split-based importance was less trustworthy: it gave Food and Feeling 10.3% and 7.9% of the credit, yet shuffling them costs only 1.3 and 0.4 points. [Importance by field](../method%281%29RF/experiments/importance.csv) · [Importance figure](../method%281%29RF/figures/importance.png)

13. **How stable and reliable were the forest's predictions?** If you examined different seeds, confidence scores, or probability metrics, what did they show? Explain what the available evidence supports about variability or calibration and what remains unresolved.

    The labels are stable across seeds, but the probabilities are too cautious. With the folds and features fixed, the locked forest scored 91.95%, 91.57% and 91.76% on three seeds, a spread of two rows. Single predictions move more: 97.1% and 97.9% of labels matched the seed-42 labels, so 2–3% of rows change sport with the seed. A gap of a few rows between two settings is therefore not meaningful on its own.

    On OOF rows the average top probability was 72.2% while 91.95% of labels were correct. On validation the figures were 68.5% and 89.7%. Accuracy was above confidence in every band:

    | Top probability | Rows | Average confidence | Correct |
    |---|---:|---:|---:|
    | Below 0.6 | 138 | 50.0% | 76.1% |
    | 0.6 to 0.8 | 182 | 70.8% | 95.6% |
    | 0.8 to 0.95 | 176 | 87.4% | 99.4% |
    | 0.95 and above | 26 | 97.2% | 100% |

    The ordering is still useful: wrong predictions averaged 51.5% confidence against 74.0% for correct ones.

    Trying more features per split gave sharper probabilities, and beyond √D it lowered accuracy: in the 100-word grid runs the average top probability rose from 65.3% at half of √D to 72.3% at √D and 83.1% at D/2. That trend is measured. Our untested explanation is that with only about 20 of 420 columns on offer, many trees never get to use a row's strongest clue, so their answers spread out.

    Still unresolved: we have not tested a calibration step, we used only three seeds, and all the confidence figures come from students, so the pattern may differ for the instructors' answers. [Seed and calibration diagnostics](../method%281%29RF/experiments/diagnostics.json)

## Basis

The questions follow the model-related requirements in `CSC311_Project_Instructions.pdf` (Section 3.5 and Table 4) and `CSC311_Project_Report_Template_202609_Solutions.pdf` (Sections 3–6). Shared data exploration, the final comparison across model families, final model selection, and the single-number projected hidden-test accuracy will be consolidated by the report editor.
