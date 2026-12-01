"""L1 — данные и схема."""

import pandas as pd
import pytest


class TestSchema:
    def test_columns(self, schema):
        assert list(schema.columns) == ["feature", "type", "allowed"]

    def test_feature_count(self, schema):
        assert len(schema) == 19

    def test_all_training_features_present(self, schema):
        from conftest import FEATURE_COLUMNS
        assert set(schema["feature"]) == set(FEATURE_COLUMNS)

    def test_no_duplicates(self, schema):
        assert not schema["feature"].duplicated().any()


class TestDataQuality:
    def test_blank_total_charges_only_for_tenure_zero(self, raw_df):
        total = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        blank = total.isna()
        assert (raw_df.loc[blank, "tenure"] == 0).all(), "TotalCharges пуст при tenure > 0"

    def test_no_nan_after_preprocessing(self, prepared):
        _, X, _ = prepared
        assert X.isna().sum().sum() == 0

    def test_customer_id_unique(self, raw_df):
        assert raw_df["customerID"].is_unique

    @pytest.mark.parametrize("col", ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"])
    def test_binary_categories(self, raw_df, col):
        assert set(raw_df[col].unique()) <= {"Yes", "No", "Male", "Female"}

    def test_target_values(self, raw_df):
        assert set(raw_df["Churn"].unique()) == {"No", "Yes"}

    @pytest.mark.parametrize("col", ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"])
    def test_internet_service_consistency(self, raw_df, col):
        no_internet = raw_df["InternetService"].eq("No")
        no_service = raw_df[col].eq("No internet service")
        assert (no_internet == no_service).all()

    def test_phone_service_consistency(self, raw_df):
        no_phone = raw_df["PhoneService"].eq("No")
        no_lines = raw_df["MultipleLines"].eq("No phone service")
        assert (no_phone == no_lines).all()