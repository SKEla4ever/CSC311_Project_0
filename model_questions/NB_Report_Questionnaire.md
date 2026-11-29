# CSC311 Part 2 — Mixed-feature Naive Bayes Report Questions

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

## Additional questions for the Naive Bayes author

10. **How did you match the different feature types to likelihood distributions?** Explain the actual representation and likelihood used for numeric or ordinal inputs, multi-select responses, colour, text, and status information. Why were these choices reasonable, and where might they fit the data poorly?

11. **How did you estimate the class prior and likelihood parameters?** Explain the relevant counting rules, denominators, means or variances, smoothing, variance floors, and handling of unseen values. What did tuning these choices reveal? If you use a Bayesian interpretation, make clear whether the estimator is a posterior mean or MAP estimate and which prior it assumes.

12. **How did your model distinguish missing information, an explicit “none” response, and observed absence?** Walk through one example of how status and content affect a class score. When is a content likelihood included or omitted, which observations contribute to its parameter estimate, and how did you avoid counting the same information twice?

13. **Which Naive Bayes assumptions are most questionable for this dataset, and what did the results suggest about their consequences?** Consider correlated fields or words, distribution mismatch, and probability confidence. Why might classification still work despite imperfect assumptions? Explain how log-space scoring and normalization were handled, and separate measured weaknesses from hypotheses.

## Basis

The questions follow the model-related requirements in `CSC311_Project_Instructions.pdf` (Section 3.5 and Table 4) and `CSC311_Project_Report_Template_202609_Solutions.pdf` (Sections 3–6). Shared data exploration, the final comparison across model families, final model selection, and the single-number projected hidden-test accuracy will be consolidated by the report editor.
