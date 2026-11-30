import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier

from churn_workflow import (
    CATEGORICAL,
    CUSTOMER_ID,
    FEATURES,
    NUMERIC,
    TARGET,
    read_accounts,
    score_from_csv,
    split_customers,
)


def sample_accounts(count):
    fields = {column: 1 for column in NUMERIC}
    fields.update(dict.fromkeys(CATEGORICAL, "Example"))
    return pd.DataFrame([
        {**fields, CUSTOMER_ID: f"{index:04}", TARGET: "Yes" if index % 4 == 0 else "No"}
        for index in range(count)
    ])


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
        model = DummyClassifier(strategy="prior").fit(accounts[FEATURES], accounts[TARGET].eq("Yes"))
        bundle = {"pipeline": model, "priority_cutoffs": {"medium": 0.2, "high": 0.5}}
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            model_path = directory / "model.joblib"
            input_csv = directory / "accounts.csv"
            output = directory / "review.csv"
            joblib.dump(bundle, model_path)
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


if __name__ == "__main__":
    unittest.main()
