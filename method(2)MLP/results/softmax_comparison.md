# Linear softmax comparison

The reference used zero-initialized full-batch gradient descent on mean cross-entropy with weight-only L2 and Armijo backtracking. The five respondent-grouped folds evaluated all 15 combinations of three representations and five L2 coefficients. All 75 fits reached a gradient infinity norm at most 1e-6, using 35–748 updates.

The selection rule chose `tfidf_l2_0.01`. Its pooled OOF accuracy was 91.95%, macro-F1 0.9194, NLL 0.2736, and Brier score 0.1420.

On the same 522 rows, the seed-42 MLP obtained 91.95% accuracy. The paired MLP minus softmax difference was +0.00 percentage points (95% respondent-bootstrap interval [-1.72, +1.72], 2,000 resamples, seed 311). Both pipelines were selected using these folds, so this comparison describes development performance.

| True class | Both correct | Only MLP correct | Only softmax correct | Both wrong |
|---|---:|---:|---:|---:|
| Baseball | 158 | 2 | 4 | 10 |
| Basketball | 162 | 5 | 2 | 5 |
| Soccer | 150 | 3 | 4 | 17 |
| All | 470 | 10 | 10 | 32 |

## External validation

The locked MLP correctly classified 150/174 (86.21%) and the locked softmax reference correctly classified 153/174 (87.93%). The paired MLP minus softmax difference was -1.72 percentage points (95% respondent-bootstrap interval [-5.19, +1.72]). Only the MLP was correct on 4 rows, only softmax on 7, and both were wrong on 17.
