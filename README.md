# Fraud Detection: Why Accuracy Is the Wrong Metric

An analysis of credit card transaction data comparing several classification models for fraud detection — and a demonstration of why a model can score 98% accuracy while being completely useless.

## The headline finding

| Model | Fraud caught | Fraud missed | False alerts | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 1 | 4 | 85 | 0.64 |
| Random Forest | 0 | 5 | 0 | **0.98** |
| Random Forest (threshold 0.10) | 0 | 5 | 14 | 0.92 |
| Random Forest (threshold 0.03) | 0 | 5 | 53 | 0.77 |
| Scaled Logistic Regression | 1 | 4 | 85 | 0.64 |

The Random Forest achieved the **highest accuracy of any model tested — and caught zero fraud.**

It scored 0.98 by learning to predict "not fraud" for every single transaction. Because fraudulent transactions are a tiny fraction of the dataset, a model that never flags anything is right almost all the time. This is the **accuracy paradox**, and it is the central lesson of this project.

If this model were deployed, it would report excellent performance metrics while allowing every fraudulent transaction through.

## Why this matters

Fraud detection is an extreme class imbalance problem. The cost of the two error types is wildly asymmetric:

- A **missed fraud** (false negative) means real financial loss and a defrauded customer
- A **false alert** (false positive) means an inconvenienced customer and analyst review time

Accuracy treats these identically. It is therefore the wrong metric for this problem, and any evaluation that reports accuracy alone is hiding the failure rather than measuring it.

## Threshold tuning did not rescue the Random Forest

The default classification threshold of 0.50 was lowered to make the model more willing to flag transactions:

- **Threshold 0.10** — 14 false alerts, still zero fraud caught
- **Threshold 0.03** — 53 false alerts, still zero fraud caught

Lowering the threshold produced more noise without producing a single additional detection. The model had not learned a useful decision boundary for the minority class; it had learned to ignore it. No threshold can recover signal that was never learned.

This is worth stating plainly because threshold tuning is often presented as the fix for imbalanced classification. Here it demonstrably was not.

## Logistic Regression: worse accuracy, better behaviour

Logistic Regression scored 0.64 — far "worse" by accuracy — while catching 1 of 5 fraud cases at the cost of 85 false alerts.

It is still not a good detector. But it is a model that *attempts the task*, and in a domain where a missed fraud costs more than a false alarm, catching 1 of 5 is strictly more useful than catching 0 of 5. The accuracy ranking inverts the usefulness ranking.

**Feature scaling made no difference.** Scaled and unscaled Logistic Regression produced identical results across every metric, indicating the features were already on comparable scales — expected, since this dataset's features are PCA-transformed.

## Dataset

The Credit Card Fraud Detection dataset from Kaggle: anonymised credit card transactions labelled fraudulent or legitimate, with features that have been PCA-transformed for privacy.

The test set used here contained only 5 fraud cases, indicating a sampled subset rather than the full dataset. Every metric above therefore carries wide error bars, and the conclusions should be read as directional rather than precise.

## Tools

- Python
- pandas, numpy — data handling
- scikit-learn — modelling and evaluation
- matplotlib — visualisation
- Jupyter — analysis environment

## Repository contents

```
Notebooks/                        Analysis and model training
Screenshots/                      Visual output
model_comparison_results.csv      Full results table
Requirements.txt                  Dependencies
```

## What I would do differently

The results above point at specific, named next steps rather than vague improvement:

- **Evaluate with precision, recall, and F1 instead of accuracy.** With 5 positive cases, accuracy is actively misleading.
- **Address the class imbalance directly** — class weighting, SMOTE, or undersampling the majority class. This is the actual root cause, and no amount of threshold tuning substitutes for it.
- **Use a larger sample.** Five positive cases in the test set cannot support confident conclusions about any model.
- **Report precision-recall curves rather than ROC curves.** ROC is optimistic under heavy imbalance; PR curves are the standard for this problem.
- **Add cross-validation** so results are not an artefact of one particular split.

## What this project demonstrates

- Comparative model evaluation, and reading results critically rather than reporting the best number
- Recognising the accuracy paradox in imbalanced classification
- Threshold tuning, and understanding its limits
- Reasoning about asymmetric error costs in a real business context
- Documenting a negative result honestly

---

*This project is presented as a diagnostic exercise, not a working fraud detection system. The models tested do not perform well enough for practical use, and identifying why is the point.*
