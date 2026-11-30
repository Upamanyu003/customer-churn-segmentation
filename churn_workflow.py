"""Train a Telco churn model and export accounts ranked for retention review."""

import argparse
import hashlib
import json
from datetime import date
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CUSTOMER_ID = "customerID"
TARGET = "Churn"
SEED = 42
REVIEW_SIZES = (20, 40, 60)
PRIORITIES = ("High", "Medium", "Low")
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
REVIEW_CONTEXT = ["Contract", "tenure", "MonthlyCharges", "InternetService", "TechSupport"]


def read_accounts(path, *, labeled=False):
    accounts = pd.read_csv(path, dtype={CUSTOMER_ID: "string"})
    required = [CUSTOMER_ID, *FEATURES]
    if labeled:
        required.append(TARGET)
    missing = sorted(set(required) - set(accounts.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if accounts.empty:
        raise ValueError("The input CSV has no customer rows.")

    accounts = accounts.loc[:, required].copy()
    accounts[CUSTOMER_ID] = accounts[CUSTOMER_ID].str.strip()
    ids = accounts[CUSTOMER_ID]
    if ids.isna().any() or ids.eq("").any() or not ids.is_unique:
        raise ValueError("Each row must have a nonempty, unique customerID.")

    for column in NUMERIC:
        values = accounts[column].replace(r"^\s*$", np.nan, regex=True)
        numeric = pd.to_numeric(values, errors="coerce")
        if (values.notna() & ~np.isfinite(numeric)).any():
            raise ValueError(f"{column} contains a nonnumeric or infinite value.")
        accounts[column] = numeric
    for column in CATEGORICAL:
        accounts[column] = accounts[column].astype("object")

    if labeled:
        if not accounts[TARGET].isin(["No", "Yes"]).all():
            raise ValueError("Churn must contain only Yes or No.")
        accounts[TARGET] = accounts[TARGET].map({"No": 0, "Yes": 1})
    return accounts


def split_customers(accounts):
    development, holdout = train_test_split(
        accounts, test_size=0.2, stratify=accounts[TARGET], random_state=SEED
    )
    return development, holdout


def make_search(cv, jobs):
    preprocessing = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]),
            NUMERIC,
        ),
        (
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            CATEGORICAL,
        ),
    ])
    selector = RFE(
        LogisticRegression(max_iter=1000, random_state=SEED),
        n_features_to_select=5,
        step=0.5,
    )
    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("selection", "passthrough"),
        ("model", LogisticRegression()),
    ])
    candidates = [
        {
            "selection": ["passthrough", selector],
            "model": [LogisticRegression(max_iter=1000, random_state=SEED)],
            "model__C": [0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        },
        {
            "selection": ["passthrough", selector],
            "model": [RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1)],
            "model__max_depth": [8, None],
            "model__min_samples_leaf": [5, 15],
            "model__class_weight": [None, "balanced"],
        },
    ]
    return GridSearchCV(
        pipeline,
        candidates,
        cv=cv,
        scoring={"average_precision": "average_precision", "roc_auc": "roc_auc"},
        refit="average_precision",
        n_jobs=jobs,
        error_score="raise",
    )


def rank_accounts(accounts, scores, cutoffs):
    ranked = accounts.loc[:, [CUSTOMER_ID, *REVIEW_CONTEXT]].copy()
    ranked["churn_score"] = scores
    ranked["outreach_priority"] = np.select(
        [scores >= cutoffs["high"], scores >= cutoffs["medium"]],
        PRIORITIES[:2],
        default=PRIORITIES[2],
    )
    ranked = ranked.sort_values(["churn_score", CUSTOMER_ID], ascending=[False, True])
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked[["rank", CUSTOMER_ID, "churn_score", "outreach_priority", *REVIEW_CONTEXT]]


def evaluate(model, holdout, cutoffs):
    features, labels = holdout[FEATURES], holdout[TARGET]
    scores = model.predict_proba(features)[:, 1]
    predicted = model.predict(features)
    ranked = rank_accounts(holdout, scores, cutoffs).assign(actual_churn=labels)
    prevalence = float(labels.mean())
    churners = int(labels.sum())
    ranking_metrics = []
    for limit in REVIEW_SIZES:
        shortlist = ranked.head(limit)
        captured = int(shortlist["actual_churn"].sum())
        precision = captured / len(shortlist)
        ranking_metrics.append({
            "requested_accounts": limit,
            "accounts_reviewed": len(shortlist),
            "churners_captured": captured,
            "precision": precision,
            "recall": captured / churners,
            "lift": precision / prevalence,
        })
    tiers = []
    for priority in PRIORITIES:
        tier = ranked.loc[ranked["outreach_priority"].eq(priority), "actual_churn"]
        tiers.append({
            "priority": priority,
            "accounts": len(tier),
            "churners": int(tier.sum()),
            "observed_churn_rate": float(tier.mean()) if len(tier) else None,
        })
    return {
        "accuracy": accuracy_score(labels, predicted),
        "majority_class_accuracy": max(prevalence, 1 - prevalence),
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            labels, predicted, output_dict=True, zero_division=0
        ),
        "ranking": ranking_metrics,
        "priority_tiers": tiers,
    }


def train_model(accounts, *, jobs=1):
    development, holdout = split_customers(accounts)
    overlap = set(development[CUSTOMER_ID]) & set(holdout[CUSTOMER_ID])
    if overlap:
        raise ValueError("Training and holdout contain the same customer IDs.")

    features, labels = development[FEATURES], development[TARGET]
    if labels.value_counts().min() < 5 or labels.nunique() < 2:
        raise ValueError("Five-fold validation needs at least five training accounts per class.")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = make_search(folds, jobs)
    search.fit(features, labels)
    model = search.best_estimator_

    # Derive priority thresholds from development predictions made outside each fit.
    oof_scores = cross_val_predict(
        model, features, labels, cv=folds, method="predict_proba", n_jobs=jobs
    )[:, 1]
    medium, high = np.quantile(oof_scores, [0.5, 0.8])
    cutoffs = {"medium": float(medium), "high": float(high)}

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results["model"] = cv_results["param_model"].map(lambda estimator: type(estimator).__name__)
    cv_leaders = (
        cv_results.sort_values("rank_test_average_precision")
        .drop_duplicates("model")
        .loc[:, ["model", "mean_test_average_precision", "mean_test_roc_auc"]]
        .to_dict("records")
    )
    selection = model["selection"]
    feature_names = model["preprocessing"].get_feature_names_out()
    if selection != "passthrough":
        feature_names = feature_names[selection.get_support()]
    metrics = {
        "split": {
            "seed": SEED,
            "development_accounts": len(development),
            "development_churners": int(labels.sum()),
            "holdout_accounts": len(holdout),
            "holdout_churners": int(holdout[TARGET].sum()),
            "shared_customer_ids": len(overlap),
        },
        "cross_validation": cv_leaders,
        "selected_model": type(model["model"]).__name__,
        "model_parameters": {
            key.removeprefix("model__"): value
            for key, value in search.best_params_.items()
            if key.startswith("model__")
        },
        "selected_features": feature_names.tolist(),
        "priority_cutoffs": cutoffs,
        "holdout": evaluate(model, holdout, cutoffs),
    }
    return {"pipeline": model, "priority_cutoffs": cutoffs}, metrics, holdout.drop(columns=TARGET)


def train_from_csv(path, output_dir, *, jobs=1):
    source = path.read_bytes()
    accounts = read_accounts(BytesIO(source), labeled=True)
    bundle, metrics, holdout_accounts = train_model(accounts, jobs=jobs)
    metrics["source_csv_sha256"] = hashlib.sha256(source).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "churn_model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    holdout_accounts.to_csv(output_dir / "holdout_accounts.csv", index=False)
    return metrics


def score_from_csv(path, model_path, output, review_date, *, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("The outreach limit must be a positive integer.")
    accounts = read_accounts(path)
    bundle = joblib.load(model_path)
    scores = bundle["pipeline"].predict_proba(accounts[FEATURES])[:, 1]
    ranked = rank_accounts(accounts, scores, bundle["priority_cutoffs"])
    if limit is not None:
        ranked = ranked.head(limit).copy()
    ranked.insert(0, "review_date", review_date.isoformat())
    output.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(output, index=False, float_format="%.10f")
    return ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate from a labeled Telco CSV.")
    train.add_argument("--input", required=True, type=Path)
    train.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    train.add_argument("--jobs", type=int, default=1, help="Parallel cross-validation jobs.")
    score = commands.add_parser("score", help="Rank an eligible-account snapshot.")
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--model", type=Path, default=Path("artifacts/churn_model.joblib"))
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("--review-date", required=True, type=date.fromisoformat)
    score.add_argument("--limit", type=int, help="Maximum accounts to export. Defaults to all.")
    args = parser.parse_args()
    try:
        if args.command == "train":
            metrics = train_from_csv(args.input, args.output_dir, jobs=args.jobs)
            holdout = metrics["holdout"]
            print(f"Selected model: {metrics['selected_model']}")
            print(f"Holdout ROC-AUC: {holdout['roc_auc']:.4f}")
            print(f"Holdout average precision: {holdout['average_precision']:.4f}")
            print(f"Model and evaluation written to {args.output_dir}")
        else:
            ranked = score_from_csv(args.input, args.model, args.output, args.review_date, limit=args.limit)
            print(f"Exported {len(ranked)} ranked accounts to {args.output}")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
