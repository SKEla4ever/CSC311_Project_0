# Three-model survey ensemble

Both ensembles start with the same three saved models. For each survey response, Random Forest, MLP and mixed Naive Bayes each return three probabilities in the order Baseball, Basketball, Soccer.

## Prediction workflow

```mermaid
flowchart TD
    A["One survey response"] --> B["Run Random Forest, MLP and Naive Bayes"]
    B --> C["Three probabilities per model"]
    C --> D["Equal-weight averaging"]
    D --> E["Average each sport's probability across the three models"]
    C --> F["Logistic stacking"]
    F --> G["Feed all nine probabilities into the trained logistic regression"]
    E --> H["Choose the sport with the highest output probability"]
    G --> H
```

### Equal-weight averaging

Each model contributes one-third of the probability for each sport. This rule is fixed, so it requires no additional training. Consider one hypothetical response:

| Model | Baseball | Basketball | Soccer |
| --- | ---: | ---: | ---: |
| Random Forest | 45% | 35% | 20% |
| MLP | 40% | 35% | 25% |
| Naive Bayes | 5% | 80% | 15% |
| **Equal-weight average** | **30%** | **50%** | **20%** |

The ensemble predicts **Basketball**. Its average is `(35% + 35% + 80%) / 3 = 50%`. Although two models give Baseball a slight lead, the high Basketball probability from Naive Bayes tips the average.

### Logistic stacking

1. **Build the training inputs.** For each of the 522 training responses, take the three models' out-of-fold probabilities. Each prediction came from a model fitted with that respondent's entire fold held out. Join the three predictions for the same response to get nine numbers, and use the true sport as the training label.
2. **Fit the stack.** Train a multinomial logistic regression on those nine inputs. It learns a separate weight for every input and output sport, plus a bias for each sport. Save the fitted coefficients in `stack_model.json`.
3. **Predict a new response.** Run the three saved base models and put their nine probabilities in the same order used during training. The stack applies the saved weights and biases to compute three scores, then converts them to probabilities with softmax. The sport with the highest probability wins.

Given the same hypothetical inputs above, the saved stack produces **19.3% Baseball, 58.6% Basketball and 22.1% Soccer**. Both methods pick Basketball, but the learned combination assigns it 58.6%, compared with 50% under equal weighting.

## Use the saved model

From the ensemble folder, with NumPy and pandas installed, pass a CSV with the twelve original survey headers. Both methods return one sport label per row in input order.

```python
from ensemble import predict_all

stacked_labels = predict_all("responses.csv")
averaged_labels = predict_all("responses.csv", method="average")
```

Keep the three sibling method folders in place. The stack coefficients are in `stack_model.json`. For probability vectors in Baseball, Basketball, Soccer order, use `predict_probabilities` with the same arguments.

## Reproduce the comparison

Run `python train_stack.py` from this folder to refit the stack coefficients and print the validation scores. The inputs are the finalists' out-of-fold training probabilities for 522 responses from 174 respondents. The script selects the MLP pipeline and seed recorded in its saved configuration, aligns rows by the original row index, and checks labels, respondents and fold assignments. Only the nine probabilities enter the stack. The L2 penalty is fixed at 0.005 on the weights, and the intercept is unpenalized.

| Method | Correct on validation | Accuracy | Macro-F1 | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 156/174 | 89.66% | 0.8969 | 0.4558 |
| MLP | 150/174 | 86.21% | 0.8627 | 0.3364 |
| Naive Bayes | 149/174 | 85.63% | 0.8570 | 0.4076 |
| Equal-weight average | 152/174 | 87.36% | 0.8742 | 0.3155 |
| Logistic stack | 153/174 | 87.93% | 0.8801 | 0.3094 |

The stack had the lowest validation log loss. Random Forest correctly classified three more responses. The paired 95% bootstrap interval for the stack's accuracy minus Random Forest's was −5.17 to +1.72 percentage points, resampling the 58 validation respondents in 2,000 draws. These are exploratory validation results. The internal test split remains sealed.
