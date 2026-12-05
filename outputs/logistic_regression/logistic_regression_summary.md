# Logistic Regression Summary (DS 6021)

## Research question
What predicts whether a festival film gets a US theatrical release within 2 years?

## Data and split
- Analytic rows: 26,854
- Train/Val/Test rows: 13,926 / 4,075 / 8,853
- Test positive rate: 0.198

## Final model protocol
- Model selection used validation metrics only; test set was not used for model choice.
- Selected model: film_plus_festival | lasso_logit (C=1.0)

## Held-out test result for selected model
- ROC-AUC: 0.872
- PR-AUC: 0.651
- F1 / Precision / Recall: 0.599 / 0.660 / 0.549

## Baseline and diagnostics
- Majority-class baseline (best feature-set row) PR-AUC: 0.198, ROC-AUC: 0.500
- Non-converged validation fits among logistic candidates: 0

## Festival incremental value
- Best film+festival vs best film-only: ΔPR-AUC=0.080, ΔROC-AUC=0.035

## Caveats
- Associations only (no causal claims).
- Potential data coverage bias and remaining censoring edge cases near cutoff.
- Class imbalance requires PR-AUC and threshold-aware interpretation.

## AI disclosure
- This notebook was AI-assisted and human-reviewed for logic, leakage controls, and output validation per course rubric.