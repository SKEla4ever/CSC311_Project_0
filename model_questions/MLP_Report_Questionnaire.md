# CSC311 Part 2 — MLP Report Questions

These questions are prompts for your model's contribution to the final report. Discuss them in whatever order and format best explains your work, drawing on experiments you actually completed. Where useful, refer to existing code, figures, or results, and distinguish observations from explanations or untested ideas.

## Questions for every model author

1. **Why did you choose this model for our dataset?** Which properties of the survey responses made it a promising choice, what patterns did you expect it to capture, and where did you expect it to struggle?

2. **What were your most important design decisions, and how did you arrive at them?** Which choices came from the shared proposal, which did you develop or change yourself, and what alternatives did you consider? Explain why you kept the current choices and whether the results changed your initial thinking.

3. **What does your actual modelling pipeline look like?** Explain which inputs you used, how you represented and processed them, and how the model was fitted. Which preprocessing choices were particularly important for your model, and did you depart from the shared pipeline? Mention the libraries or custom code that materially shaped your implementation.

4. **How did you tune the model, and what evidence supports the selected configuration?** Which hyperparameters and representation choices did you actually vary, what values or ranges did you explore, and why? Explain your search strategy, selection metric, and what you learned from the alternatives, including unsuccessful or inconclusive trials.

5. **How did you evaluate the model and keep the comparisons reliable?** Explain the respondent-grouped splits or CV folds you used, where preprocessing was fitted, and how fitting, tuning, early stopping, and evaluation were separated. Were any scores used repeatedly to revise the model, and how does that affect your interpretation? Discuss the existing development procedure; answering this question does not require accessing the reserved internal test.

6. **What results best describe your model's performance, and why are those metrics useful?** Report the available Accuracy and at least one additional metric, identifying the evaluation setting and aggregation method. What do training, CV/OOF, and any already available validation results tell you? Which existing results files or figures support your conclusions?

7. **What were the most informative experimental findings and error patterns?** Which classes or response types were difficult, and what evidence supports your explanation? Discuss any completed ablations, feature analyses, learning curves, or seed comparisons that changed your understanding. When comparing variants, explain what changed and what was kept fixed.

8. **What are the main limitations of your model and the evidence collected so far?** Which conclusions are well supported, which remain tentative, and what might change for unseen respondents? If you could make one further improvement, what would you prioritize, why, and how would you evaluate it using development data?

9. **What did you personally contribute, and what was your most important lesson learned?** Which parts of the design, implementation, experiments, or analysis were your work, and which sources, external code, or tools influenced it?

## Additional questions for the MLP author

10. **Why did you choose this architecture and capacity?** Describe the actual input dimension, hidden layers and widths, activations, output layer, and parameter count if recorded. How did the dataset size and input representation influence these choices, and what did comparisons with other architectures reveal?

11. **What exact objective did you optimize, and how do you interpret it probabilistically?** Explain the cross-entropy convention and any regularization, including its coefficient and which parameters were penalized. How does this relate to conditional MLE or a Gaussian-prior MAP interpretation, and what does it tell us about the distinction between class probabilities and a posterior over weights?

12. **How did you train the network, and why did you choose that procedure?** Describe the initialization, optimizer, learning rate or schedule, batch size, epoch budget, and seeds. If you used early stopping, explain its criterion, data source, and checkpoint rule, including how these were handled during CV and any later refit.

13. **What did the experiments reveal about the MLP's strengths and weaknesses?** Discuss the available evidence on width, regularization, learning rate, training curves, text inputs, or seed sensitivity. Did the evidence support your initial expectations? If you examined NLL, Brier score, or calibration, what did you learn about probability quality beyond classification accuracy?

## Basis

The questions follow the model-related requirements in `CSC311_Project_Instructions.pdf` (Section 3.5 and Table 4) and `CSC311_Project_Report_Template_202609_Solutions.pdf` (Sections 3–6). Shared data exploration, the final comparison across model families, final model selection, and the single-number projected hidden-test accuracy will be consolidated by the report editor.
