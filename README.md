# Customer Churn Prediction and Retention Prioritization

Train a churn ranking model on the IBM Telco sample and export a prioritized account list for a simulated retention review. The [sample outreach list](examples/simulated_retention_review.csv) contains 40 accounts as an example. The list size is configurable.

## Run the project

Use Python 3.12 and install the dependencies with `python -m pip install -r requirements.txt`. Save the dataset as `data/Telco-Customer-Churn.csv`. [Download the IBM Telco CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv)

```bash
python churn_workflow.py train --input data/Telco-Customer-Churn.csv --jobs 2 --selection-capacity 40

python churn_workflow.py score --input artifacts/holdout_accounts.csv \
  --output artifacts/retention_review.csv --review-date 2026-11-30 --limit 40
```

Set `--selection-capacity` to the expected contact capacity when comparing candidates during training. It defaults to 40 for this example. Set `--limit` to the capacity for a particular export, or omit it to rank every eligible account. The export includes all available accounts if the capacity is greater than the number available. Scores sort descending, with `customerID` breaking ties. The CSV includes the review date, rank, account ID, score, outreach priority, and observed account details such as contract, tenure, charges, internet service, and tech support.

Training writes the complete fitted pipeline to `artifacts/churn_model.joblib` and evaluation details, including the input CSV checksum, to `artifacts/metrics.json`. It also writes outcome-free holdout rows to `artifacts/holdout_accounts.csv` for the demonstration. The [notebook](MainProject%20%282%29.ipynb) uses the same workflow and includes an exploration of the development data. Open it in Jupyter from the repository root with the project dependencies installed.

## Evaluation

The raw sample contains 7,043 customers. A stratified split set aside 1,409 accounts with 374 churners (26.5%) and zero customer IDs shared with training. Five-fold cross-validation compared Logistic Regression and Random Forest by mean precision at the selection capacity, using average precision to break ties. Imputation, encoding, scaling, and optional feature selection were fitted inside the development folds. Random Forest retained all 19 raw predictors and led on development precision@40 (87.0%), followed by Logistic Regression (85.0%) and the outreach rule (82.0%).

| Holdout metric | Result |
| --- | ---: |
| ROC-AUC | 0.8413 |
| Average precision | 0.6489 |
| Accuracy | 79.91% |
| Majority-class accuracy | 73.46% |

The outreach rule ranks month-to-month accounts first, then sorts by shorter tenure, higher monthly charges, and customer ID. The model led across the development folds at the example capacity. The rule captured more churners on the historical holdout at capacities of 40 and 60. Use these as retrospective benchmarks on the same IBM snapshot.

| Outreach capacity | Forest churners | Forest precision | Forest lift vs. random | Rule churners | Rule precision |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 18 | 90.0% | 3.39× | 18 | 90.0% |
| 40 | 33 | 82.5% | 3.11× | 36 | 90.0% |
| 60 | 47 | 78.3% | 2.95× | 52 | 86.7% |

High, medium, and low outreach priorities use the 80th and 50th percentiles of out-of-fold development scores as cutoffs. Observed holdout churn rates were 66.4%, 32.8%, and 7.4% in those tiers, respectively. Use the model score for ranking. The project does not calibrate the score as an individual churn probability. Earlier notebook scores used a contaminated split after oversampling and are superseded by this evaluation.

## Weekly retention review

For a live review, supply a fresh snapshot with one row per account, the same raw model columns as the IBM file, and only information available on the review date. Use `--live` to require the fields below. If any of these fields are present, scoring applies the same checks automatically.

| Field | What the scorer checks |
| --- | --- |
| `SnapshotDate` | Every row matches `--review-date` in YYYY-MM-DD format |
| `AccountStatus` | Active, Inactive, Closed, or Suspended. Only Active rows can qualify |
| `EligibleForOutreach` | True/False, Yes/No, or 1/0. Only eligible rows can qualify |

```bash
python churn_workflow.py score --live --input data/weekly_snapshot.csv \
  --output artifacts/weekly_review.csv --review-date 2026-11-30 --limit 25
```

Each scored account needs at least 10 populated model fields. The scorer validates category values, nonnegative numeric fields, whole months for tenure, and the 0/1 SeniorCitizen flag. It writes the CSV atomically and rejects paths that match the source CSV or model. A snapshot with zero eligible accounts produces a header-only export.

The IBM sample supports retrospective evaluation on a single snapshot. Before a live pilot, validate both ranking methods on dated active-account snapshots and measure churn in a defined window after each snapshot.

Run the regression tests with `python -m unittest -v`.
