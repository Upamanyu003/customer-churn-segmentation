"""Train a Telco churn model and export accounts ranked for retention review."""

import argparse
import hashlib
import json
from datetime import date
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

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
DEFAULT_SELECTION_CAPACITY = 40
PRIORITIES = ("High", "Medium", "Low")
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
YES_NO = ("No", "Yes")
INTERNET_OPTIONS = (*YES_NO, "No internet service")
CATEGORY_VALUES = {
    "gender": ("Female", "Male"),
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": (*YES_NO, "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    "OnlineSecurity": INTERNET_OPTIONS,
    "OnlineBackup": INTERNET_OPTIONS,
    "DeviceProtection": INTERNET_OPTIONS,
    "TechSupport": INTERNET_OPTIONS,
    "StreamingTV": INTERNET_OPTIONS,
    "StreamingMovies": INTERNET_OPTIONS,
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": (
        "Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"
    ),
}
CATEGORICAL = list(CATEGORY_VALUES)
FEATURES = NUMERIC + CATEGORICAL
REVIEW_CONTEXT = ["Contract", "tenure", "MonthlyCharges", "InternetService", "TechSupport"]
LIVE_COLUMNS = ("SnapshotDate", "AccountStatus", "EligibleForOutreach")


def filter_live_accounts(accounts, review_date):
    missing = sorted(set(LIVE_COLUMNS) - set(accounts.columns))
    if missing:
        raise ValueError(f"Missing live snapshot columns: {', '.join(missing)}")
    snapshot = accounts["SnapshotDate"].astype("string").str.strip()
    if not snapshot.eq(review_date.isoformat()).fillna(False).all():
        raise ValueError("Every SnapshotDate must match the review date in YYYY-MM-DD format.")

    status = accounts["AccountStatus"].astype("string").str.strip().str.lower()
    if not status.isin(["active", "inactive", "closed", "suspended"]).all():
        raise ValueError("AccountStatus must be Active, Inactive, Closed, or Suspended.")
    eligibility = accounts["EligibleForOutreach"].astype("string").str.strip().str.lower()
    eligible = eligibility.isin(["true", "yes", "1"])
    ineligible = eligibility.isin(["false", "no", "0"])
    if not (eligible | ineligible).all():
        raise ValueError("EligibleForOutreach must be True/False, Yes/No, or 1/0.")
    return accounts.loc[status.eq("active") & eligible]


def read_accounts(path, *, labeled=False, review_date=None, live=False):
    accounts = pd.read_csv(path, dtype={CUSTOMER_ID: "string"})
    required = [CUSTOMER_ID, *FEATURES]
    if labeled:
        required.append(TARGET)
    missing = sorted(set(required) - set(accounts.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    live_snapshot = not labeled and (live or bool(set(LIVE_COLUMNS).intersection(accounts.columns)))
    if accounts.empty and not live_snapshot:
        raise ValueError("The input CSV has no customer rows.")

    accounts[CUSTOMER_ID] = accounts[CUSTOMER_ID].str.strip()
    ids = accounts[CUSTOMER_ID]
    if ids.isna().any() or ids.eq("").any() or not ids.is_unique:
        raise ValueError("Each row must have a nonempty, unique customerID.")

    if live_snapshot:
        if review_date is None:
            raise ValueError("A review date is required for a live account snapshot.")
        accounts = filter_live_accounts(accounts, review_date)
    accounts = accounts.loc[:, required].copy()

    for column in NUMERIC:
        values = accounts[column].astype("string").str.strip().replace("", pd.NA)
        numeric = pd.to_numeric(values, errors="coerce")
        invalid = values.notna() & (~np.isfinite(numeric) | numeric.lt(0)).fillna(True)
        if invalid.any():
            raise ValueError(f"{column} must contain finite, nonnegative numbers or blanks.")
        accounts[column] = numeric if column in {"SeniorCitizen", "tenure"} else numeric.astype(float)
    if not accounts["SeniorCitizen"].dropna().isin([0, 1]).all():
        raise ValueError("SeniorCitizen must be 0 or 1.")
    tenure = accounts["tenure"].dropna()
    if not tenure.mod(1).eq(0).all():
        raise ValueError("tenure must be a whole number of months.")

    for column, allowed in CATEGORY_VALUES.items():
        values = accounts[column].astype("string").str.strip().replace("", pd.NA)
        if (values.notna() & ~values.isin(allowed)).any():
            raise ValueError(f"{column} contains an unrecognized category. Expected: {', '.join(allowed)}.")
        accounts[column] = values.astype(object).where(values.notna(), np.nan)
    if accounts[FEATURES].notna().sum(axis=1).lt(len(FEATURES) // 2 + 1).any():
        raise ValueError("Each scored or training account needs at least 10 populated model features.")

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


def precision_at_capacity(estimator, features, labels, *, customer_ids, capacity):
    scores = estimator.predict_proba(features)[:, 1]
    ids = customer_ids.loc[features.index].to_numpy(dtype=str)
    order = np.lexsort((ids, -scores))
    return float(np.asarray(labels)[order[:capacity]].mean())


def best_candidate(results):
    precision = results["mean_test_precision_at_capacity"]
    average_precision = results["mean_test_average_precision"]
    return int(np.lexsort((-average_precision, -precision))[0])


def make_search(cv, jobs, customer_ids, capacity):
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
        scoring={
            "precision_at_capacity": partial(
                precision_at_capacity, customer_ids=customer_ids, capacity=capacity
            ),
            "average_precision": "average_precision",
            "roc_auc": "roc_auc",
        },
        refit=best_candidate,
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


def rank_outreach_rule(accounts):
    return accounts.assign(month_to_month=accounts["Contract"].eq("Month-to-month")).sort_values(
        ["month_to_month", "tenure", "MonthlyCharges", CUSTOMER_ID],
        ascending=[False, True, False, True],
    )


def summarize_ranking(ranked_labels, sizes):
    prevalence = float(ranked_labels.mean())
    churners = int(ranked_labels.sum())
    ranking_metrics = []
    for limit in sizes:
        shortlist = ranked_labels.head(limit)
        captured = int(shortlist.sum())
        precision = captured / len(shortlist)
        ranking_metrics.append({
            "requested_accounts": limit,
            "accounts_reviewed": len(shortlist),
            "churners_captured": captured,
            "precision": precision,
            "recall": captured / churners,
            "lift": precision / prevalence,
        })
    return ranking_metrics


def evaluate(model, holdout, cutoffs, capacity):
    features, labels = holdout[FEATURES], holdout[TARGET]
    scores = model.predict_proba(features)[:, 1]
    predicted = model.predict(features)
    ranked = rank_accounts(holdout, scores, cutoffs).assign(actual_churn=labels)
    prevalence = float(labels.mean())
    sizes = sorted({*REVIEW_SIZES, capacity})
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
        "ranking": summarize_ranking(ranked["actual_churn"], sizes),
        "rule_ranking": summarize_ranking(rank_outreach_rule(holdout)[TARGET], sizes),
        "priority_tiers": tiers,
    }


def train_model(accounts, *, jobs=1, selection_capacity=DEFAULT_SELECTION_CAPACITY):
    if selection_capacity < 1:
        raise ValueError("The model selection capacity must be a positive integer.")
    development, holdout = split_customers(accounts)
    overlap = set(development[CUSTOMER_ID]) & set(holdout[CUSTOMER_ID])
    if overlap:
        raise ValueError("Training and holdout contain the same customer IDs.")

    features, labels = development[FEATURES], development[TARGET]
    if labels.value_counts().min() < 5 or labels.nunique() < 2:
        raise ValueError("Five-fold validation needs at least five training accounts per class.")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = make_search(folds, jobs, development[CUSTOMER_ID], selection_capacity)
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
        cv_results.sort_values(
            ["mean_test_precision_at_capacity", "mean_test_average_precision"],
            ascending=False, kind="stable"
        )
        .drop_duplicates("model")
        .loc[:, [
            "model", "mean_test_precision_at_capacity", "mean_test_average_precision", "mean_test_roc_auc"
        ]]
        .to_dict("records")
    )
    rule_cv_precision = np.mean([
        rank_outreach_rule(development.iloc[validation])[TARGET].head(selection_capacity).mean()
        for _, validation in folds.split(features, labels)
    ])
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
        "selection_capacity": selection_capacity,
        "rule_mean_cv_precision_at_capacity": float(rule_cv_precision),
        "selected_model": type(model["model"]).__name__,
        "model_parameters": {
            key.removeprefix("model__"): value
            for key, value in search.best_params_.items()
            if key.startswith("model__")
        },
        "selected_features": feature_names.tolist(),
        "priority_cutoffs": cutoffs,
        "holdout": evaluate(model, holdout, cutoffs, selection_capacity),
    }
    return {"pipeline": model, "priority_cutoffs": cutoffs}, metrics, holdout.drop(columns=TARGET)


def train_from_csv(path, output_dir, *, jobs=1, selection_capacity=DEFAULT_SELECTION_CAPACITY):
    source = path.read_bytes()
    accounts = read_accounts(BytesIO(source), labeled=True)
    bundle, metrics, holdout_accounts = train_model(
        accounts, jobs=jobs, selection_capacity=selection_capacity
    )
    metrics["source_csv_sha256"] = hashlib.sha256(source).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "churn_model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    holdout_accounts.to_csv(output_dir / "holdout_accounts.csv", index=False)
    return metrics


def score_from_csv(path, model_path, output, review_date, *, limit=None, live=False):
    if limit is not None and limit < 1:
        raise ValueError("The outreach limit must be a positive integer.")
    for protected in (path, model_path):
        if output.resolve() == protected.resolve() or (
            output.exists() and protected.exists() and output.samefile(protected)
        ):
            raise ValueError("The output CSV must use a different path from the input CSV and model.")
    accounts = read_accounts(path, review_date=review_date, live=live)
    bundle = joblib.load(model_path)
    scores = (
        bundle["pipeline"].predict_proba(accounts[FEATURES])[:, 1]
        if len(accounts) else np.empty(0)
    )
    ranked = rank_accounts(accounts, scores, bundle["priority_cutoffs"])
    if limit is not None:
        ranked = ranked.head(limit).copy()
    ranked.insert(0, "review_date", review_date.isoformat())
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        ranked.to_csv(pending, index=False, float_format="%.10f")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate from a labeled Telco CSV.")
    train.add_argument("--input", required=True, type=Path)
    train.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    train.add_argument("--jobs", type=int, default=1, help="Parallel cross-validation jobs.")
    train.add_argument(
        "--selection-capacity", type=int, default=DEFAULT_SELECTION_CAPACITY,
        help="Number of outreach slots used to compare models in each validation fold.",
    )
    score = commands.add_parser("score", help="Rank an eligible-account snapshot.")
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--model", type=Path, default=Path("artifacts/churn_model.joblib"))
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("--review-date", required=True, type=date.fromisoformat)
    score.add_argument("--limit", type=int, help="Maximum accounts to export. Defaults to all.")
    score.add_argument("--live", action="store_true", help="Require and check live snapshot metadata.")
    args = parser.parse_args()
    try:
        if args.command == "train":
            metrics = train_from_csv(
                args.input, args.output_dir, jobs=args.jobs, selection_capacity=args.selection_capacity
            )
            holdout = metrics["holdout"]
            print(f"Selected model: {metrics['selected_model']}")
            print(f"Holdout ROC-AUC: {holdout['roc_auc']:.4f}")
            print(f"Holdout average precision: {holdout['average_precision']:.4f}")
            print(f"Model and evaluation written to {args.output_dir}")
        else:
            ranked = score_from_csv(
                args.input, args.model, args.output, args.review_date, limit=args.limit, live=args.live
            )
            print(f"Exported {len(ranked)} ranked accounts to {args.output}")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
