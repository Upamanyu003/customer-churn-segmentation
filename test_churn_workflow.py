import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from churn_workflow import (
    CATEGORY_VALUES,
    CUSTOMER_ID,
    FEATURES,
    NUMERIC,
    TARGET,
    best_candidate,
    precision_at_capacity,
    read_accounts,
    score_from_csv,
    split_customers,
)


def sample_accounts(count):
    fields = {column: 1 for column in NUMERIC}
    fields.update({column: options[0] for column, options in CATEGORY_VALUES.items()})
    return pd.DataFrame([
        {**fields, CUSTOMER_ID: f"{index:04}", TARGET: "Yes" if index % 4 == 0 else "No"}
        for index in range(count)
    ])


def save_dummy_model(accounts, path):
    model = DummyClassifier(strategy="prior").fit(accounts[FEATURES], accounts[TARGET].eq("Yes"))
    joblib.dump({"pipeline": model, "priority_cutoffs": {"medium": 0.2, "high": 0.5}}, path)


class ChurnWorkflowTests(unittest.TestCase):
    def test_split_preserves_prevalence_and_disjoint_customers(self):
        accounts = sample_accounts(100)
        accounts[TARGET] = accounts[TARGET].eq("Yes").astype(int)
        development, holdout = split_customers(accounts)
        self.assertEqual(len(development), 80)
        self.assertEqual(len(holdout), 20)
        self.assertTrue(set(development[CUSTOMER_ID]).isdisjoint(holdout[CUSTOMER_ID]))
        self.assertEqual(holdout[TARGET].mean(), accounts[TARGET].mean())

    def test_duplicate_customer_is_rejected_before_training(self):
        accounts = sample_accounts(8)
        accounts.loc[1, CUSTOMER_ID] = accounts.loc[0, CUSTOMER_ID]
        with TemporaryDirectory() as directory:
            input_csv = Path(directory) / "accounts.csv"
            accounts.to_csv(input_csv, index=False)
            with self.assertRaisesRegex(ValueError, "unique customerID"):
                read_accounts(input_csv, labeled=True)

    def test_csv_scoring_preserves_ids_and_respects_capacity(self):
        accounts = sample_accounts(8).iloc[::-1]
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            model_path = directory / "model.joblib"
            input_csv = directory / "accounts.csv"
            output = directory / "review.csv"
            save_dummy_model(accounts, model_path)
            accounts.to_csv(input_csv, index=False)
            report = score_from_csv(input_csv, model_path, output, date(2026, 11, 30), limit=3)
            self.assertEqual(report[CUSTOMER_ID].tolist(), ["0000", "0001", "0002"])
            self.assertEqual(report["rank"].tolist(), [1, 2, 3])
            self.assertEqual(report["outreach_priority"].tolist(), ["Medium"] * 3)
            self.assertNotIn(TARGET, report)
            self.assertEqual(len(pd.read_csv(output)), 3)
            report = score_from_csv(input_csv, model_path, output, date(2026, 11, 30))
            self.assertEqual(len(report), 8)
            report = score_from_csv(input_csv, model_path, output, date(2026, 11, 30), limit=100)
            self.assertEqual(len(report), 8)

    def test_invalid_values_are_rejected_and_isolated_blanks_are_allowed(self):
        accounts = sample_accounts(2)
        with TemporaryDirectory() as directory:
            input_csv = Path(directory) / "accounts.csv"
            for column, invalid, message in (
                ("tenure", -1, "nonnegative"),
                ("tenure", 1.5, "whole number"),
                ("MonthlyCharges", -99, "nonnegative"),
                ("TotalCharges", "infinite", "finite"),
                ("SeniorCitizen", 9, "0 or 1"),
                ("Contract", "unrecognized contract", "unrecognized category"),
            ):
                with self.subTest(column=column, value=invalid):
                    accounts.assign(**{column: invalid}).to_csv(input_csv, index=False)
                    with self.assertRaisesRegex(ValueError, message):
                        read_accounts(input_csv)
            accounts.assign(**dict.fromkeys(FEATURES)).to_csv(input_csv, index=False)
            with self.assertRaisesRegex(ValueError, "at least 10"):
                read_accounts(input_csv)
            accounts.assign(TotalCharges=" ").to_csv(input_csv, index=False)
            self.assertTrue(read_accounts(input_csv)["TotalCharges"].isna().all())

    def test_live_scoring_checks_snapshot_and_filters_eligibility(self):
        accounts = sample_accounts(4)
        review_date = date(2026, 11, 30)
        snapshot = accounts.assign(
            SnapshotDate=review_date.isoformat(),
            AccountStatus=["Active", "Closed", "Active", "Suspended"],
            EligibleForOutreach=[True, True, False, True],
        )
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            model_path = directory / "model.joblib"
            input_csv = directory / "accounts.csv"
            output = directory / "review.csv"
            save_dummy_model(accounts, model_path)
            accounts.to_csv(input_csv, index=False)
            with self.assertRaisesRegex(ValueError, "Missing live snapshot columns"):
                score_from_csv(input_csv, model_path, output, review_date, live=True)
            snapshot.to_csv(input_csv, index=False)
            report = score_from_csv(input_csv, model_path, output, review_date, live=True)
            self.assertEqual(report[CUSTOMER_ID].tolist(), ["0000"])
            original_output = output.read_bytes()
            snapshot.assign(SnapshotDate="2026-12-01").to_csv(input_csv, index=False)
            with self.assertRaisesRegex(ValueError, "SnapshotDate must match"):
                score_from_csv(input_csv, model_path, output, review_date)
            self.assertEqual(output.read_bytes(), original_output)
            snapshot.assign(EligibleForOutreach=False).to_csv(input_csv, index=False)
            report = score_from_csv(input_csv, model_path, output, review_date)
            self.assertTrue(report.empty)
            self.assertTrue(pd.read_csv(output).empty)
            snapshot.iloc[:0].to_csv(input_csv, index=False)
            report = score_from_csv(input_csv, model_path, output, review_date, live=True)
            self.assertTrue(report.empty)

    def test_export_cannot_overwrite_input_or_model(self):
        accounts = sample_accounts(4)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            model_path = directory / "model.joblib"
            input_csv = directory / "accounts.csv"
            save_dummy_model(accounts, model_path)
            accounts.to_csv(input_csv, index=False)
            for protected in (input_csv, model_path):
                with self.subTest(path=protected.name):
                    original = protected.read_bytes()
                    with self.assertRaisesRegex(ValueError, "different path"):
                        score_from_csv(input_csv, model_path, protected, date(2026, 11, 30))
                    self.assertEqual(protected.read_bytes(), original)

    def test_selection_uses_capacity_and_scoring_breaks_ties_by_id(self):
        accounts = sample_accounts(4).iloc[::-1]
        scores = DummyClassifier(strategy="prior").fit(
            accounts[FEATURES], accounts[TARGET].eq("Yes")
        )
        precision = precision_at_capacity(
            scores, accounts[FEATURES], accounts[TARGET].eq("Yes"),
            customer_ids=accounts[CUSTOMER_ID], capacity=2,
        )
        self.assertEqual(precision, 0.5)
        self.assertEqual(best_candidate({
            "mean_test_precision_at_capacity": np.array([0.7, 0.8, 0.8]),
            "mean_test_average_precision": np.array([0.95, 0.6, 0.65]),
        }), 2)


if __name__ == "__main__":
    unittest.main()
