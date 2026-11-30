# Customer Churn Prediction and Retention Prioritization

Train a churn ranking model on the IBM Telco sample and export a prioritized account list for a simulated retention review. The [sample outreach list](examples/simulated_retention_review.csv) contains 40 accounts as an example. The list size is configurable.

## Run the project

Use Python 3.12 and install the dependencies with `python -m pip install -r requirements.txt`. Save the dataset as `data/Telco-Customer-Churn.csv`. [Download the IBM Telco CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv)

```bash
python churn_workflow.py train --input data/Telco-Customer-Churn.csv --jobs 2

python churn_workflow.py score --input artifacts/holdout_accounts.csv \
  --output artifacts/retention_review.csv --review-date 2026-11-30 --limit 40
```

Change `--limit` to the team's contact capacity. Omit it to rank every account in the input. If capacity exceeds the number of accounts, the export includes all available accounts. Scores sort descending, with `customerID` breaking ties. The CSV includes the review date, rank, account ID, score, outreach priority, and observed account details such as contract, tenure, charges, internet service, and tech support.

Training writes the complete fitted pipeline to `artifacts/churn_model.joblib` and evaluation details, including the input CSV checksum, to `artifacts/metrics.json`. It also writes outcome-free holdout rows to `artifacts/holdout_accounts.csv` for the demonstration. The [notebook](MainProject%20%282%29.ipynb) uses the same workflow and includes an exploration of the development data. Open it in Jupyter from the repository root with the project dependencies installed.

## Evaluation

The raw sample contains 7,043 customers. A stratified split set aside 1,409 accounts with 374 churners (26.5%) and zero customer IDs shared with training. Five-fold cross-validation compared Logistic Regression and Random Forest by mean average precision. Imputation, encoding, scaling, and optional feature selection were fitted inside the development folds. The search compared class weighting settings using the original rows. Random Forest won and retained all 19 raw predictors. The saved pipeline applies the same preprocessing to new data.

| Holdout metric | Result |
| --- | ---: |
| ROC-AUC | 0.8413 |
| Average precision | 0.6489 |
| Accuracy | 79.91% |
| Majority-class accuracy | 73.46% |

| Outreach capacity | Actual churners in shortlist | Precision | Lift over random selection |
| ---: | ---: | ---: | ---: |
| 20 | 18 | 90.0% | 3.39× |
| 40 | 33 | 82.5% | 3.11× |
| 60 | 47 | 78.3% | 2.95× |

High, medium, and low outreach priorities use the 80th and 50th percentiles of out-of-fold development scores as cutoffs. Observed holdout churn rates were 66.4%, 32.8%, and 7.4% in those tiers, respectively. Use the model score for ranking. The project does not calibrate the score as an individual churn probability. Earlier notebook scores used a contaminated split after oversampling and are superseded by this evaluation.

## Weekly retention review

For a live review, supply a fresh snapshot containing one row per eligible active account as of the review date. Keep the same customer ID and raw feature columns as the IBM file and include only information available on that date. The scorer ignores the churn outcome column if present. The IBM sample supports retrospective evaluation on a single snapshot. A live review would require forward validation against subsequent churn outcomes before using the results operationally.

Run the regression tests with `python -m unittest -v`.
