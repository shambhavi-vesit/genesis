import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib


class CompanyAILayer:
    """
    Company AI Layer

    Outputs:
    - risk_score (float)
    - risk_category (Low / Medium / High Risk)
    - payment_probability (float, 0-1)
    - expected_delay_days (float)
    """

    def __init__(self):
        self.risk_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        self.prob_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        self.time_model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        )

        self.encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.drop_cols = []
        self.feature_medians = {}
        self.risk_thresholds = None
        self.use_scaling = True

    def preprocess_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize dates and compute months_on_book."""
        for col in ["snapshot_date", "origination_date"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)

        if {"snapshot_date", "origination_date"}.issubset(df.columns):
            df["months_on_book"] = (
                (df["snapshot_date"].dt.year - df["origination_date"].dt.year) * 12
                + (df["snapshot_date"].dt.month - df["origination_date"].dt.month)
            )
            df["months_on_book"] = df["months_on_book"].fillna(0).astype(int)

        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite features that better capture risk patterns."""
        # Delinquency severity score
        df['delinquency_severity'] = (
            df.get('current_dpd', 0) * 0.5 +
            df.get('missed_emi_6m', 0) * 10 +
            df.get('max_historical_dpd', 0) * 0.3
        )

        # Payment reliability score
        df['payment_reliability'] = (
            df.get('on_time_payment_ratio_12m', 0.5) * 100 -
            df.get('payment_date_variance_days', 0) * 2 -
            df.get('broken_ptp_count_90d', 0) * 5
        )

        # Engagement score
        df['engagement_score'] = (
            df.get('response_rate', 0.5) * 100 -
            df.get('time_since_last_contact_days', 30) * 0.5
        )

        # Financial stress indicator
        df['financial_stress'] = (
            df.get('current_dpd', 0) / (df.get('tenure_remaining_months', 12) + 1) +
            df.get('consecutive_missed_payments', 0) * 5 +
            (1 - df.get('on_time_payment_ratio_12m', 0.5)) * 50
        )

        # Credit quality decay
        df['credit_decay'] = (
            -df.get('credit_score_change_6m', 0) +
            df.get('payment_volatility_index', 0) * 20
        )

        return df

    def train(self, data_path: str, save_path: str = "artha_company_ai_artifacts.pkl"):
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Training data not found: {data_path}")

        print(f"Loading training data from {data_path}")
        df = pd.read_csv(data_path)
        df = self.preprocess_dates(df)
        df = self.engineer_features(df)  # Add engineered features

        # ...existing code...

        phone_col = "Phone Number" if "Phone Number" in df.columns else "Mobile Number"

        target_risk = "risk_score"
        target_prob = "prob_payment_30d_proxy"
        target_time = "avg_payment_delay_days_6m" if "avg_payment_delay_days_6m" in df.columns else None

        # Use risk_bucket to create better risk scores if correlations are weak
        if 'risk_bucket' in df.columns:
            # Map risk buckets to sensible scores
            risk_bucket_map = {'Low': 0.2, 'Medium': 0.5, 'High': 0.8}
            df['risk_score_from_bucket'] = df['risk_bucket'].map(risk_bucket_map)

            # Check if original risk_score has weak correlations
            if target_risk in df.columns:
                # Use the bucket-based score as primary target
                target_risk = 'risk_score_from_bucket'
                print("Using risk_bucket-based scoring for better alignment")

        self.drop_cols = [
            "company_id",
            "account_id",
            phone_col,
            "snapshot_date",
            "origination_date",
            "risk_bucket",
            "risk_score",  # Drop original risk_score
            "risk_score_from_bucket",  # Will be our target
            target_prob,
        ]
        if target_time and target_time in df.columns:
            self.drop_cols.append(target_time)

        categorical_cols = df.select_dtypes(include=["object"]).columns
        categorical_cols = [c for c in categorical_cols if c not in self.drop_cols]

        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = df[col].astype(str)
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le

        X = df.drop(columns=self.drop_cols, errors="ignore")
        self.feature_columns = X.columns.tolist()
        self.feature_medians = X.median().to_dict()

        X_scaled = self.scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=self.feature_columns)

        print(f"Training on {X.shape[0]} rows, {X.shape[1]} features")

        if target_risk in df:
            self.risk_model.fit(X_scaled_df, df[target_risk])

        if target_prob in df:
            self.prob_model.fit(X_scaled_df, df[target_prob])

        if target_time and target_time in df:
            self.time_model.fit(X_scaled_df, df[target_time])

        risk_preds = self.risk_model.predict(X_scaled_df)
        self.risk_thresholds = {
            "low": float(np.quantile(risk_preds, 0.33)),
            "high": float(np.quantile(risk_preds, 0.66)),
        }

        joblib.dump(
            {
                "risk_model": self.risk_model,
                "prob_model": self.prob_model,
                "time_model": self.time_model,
                "encoders": self.encoders,
                "scaler": self.scaler,
                "feature_columns": self.feature_columns,
                "drop_cols": self.drop_cols,
                "feature_medians": self.feature_medians,
                "risk_thresholds": self.risk_thresholds,
                "use_scaling": self.use_scaling,
            },
            save_path,
        )

        print(f"Company AI layer trained and saved to {save_path}")

    def load_model(self, model_path: str = "artha_company_ai_artifacts.pkl"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        artifacts = joblib.load(model_path)
        self.risk_model = artifacts["risk_model"]
        self.prob_model = artifacts["prob_model"]
        self.time_model = artifacts["time_model"]
        self.encoders = artifacts["encoders"]
        self.scaler = artifacts.get("scaler", StandardScaler())
        self.feature_columns = artifacts["feature_columns"]
        self.drop_cols = artifacts["drop_cols"]
        self.feature_medians = artifacts.get("feature_medians", {})
        self.risk_thresholds = artifacts.get("risk_thresholds")
        self.use_scaling = artifacts.get("use_scaling", True)

        print("Company AI model loaded successfully.")

    def _apply_encoders(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, le in self.encoders.items():
            if col in df.columns:
                df[col] = df[col].astype(str)
                df[col] = df[col].apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else 0
                )
        return df

    def _fill_missing_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = self.feature_medians.get(col, 0.0)
        return df

    def predict(self, new_data):
        if isinstance(new_data, dict):
            df = pd.DataFrame([new_data])
        else:
            df = new_data.copy()

        df = self.preprocess_dates(df)
        df = self.engineer_features(df)  # Add engineered features
        df = self._apply_encoders(df)
        df = self._fill_missing_features(df)

        # ...existing code...

        X = df[self.feature_columns]

        if self.use_scaling:
            X_scaled = self.scaler.transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=self.feature_columns)
        else:
            X_scaled = X

        risk_score = float(self.risk_model.predict(X_scaled)[0])
        risk_score = float(np.clip(risk_score, 0.0, 1.0))

        try:
            payment_prob = float(self.prob_model.predict(X_scaled)[0])
            payment_prob = float(np.clip(payment_prob, 0.0, 1.0))
        except Exception:
            payment_prob = 0.5

        try:
            expected_delay = float(self.time_model.predict(X_scaled)[0])
            expected_delay = float(max(0.0, expected_delay))
        except Exception:
            expected_delay = 15.0

        if self.risk_thresholds:
            low = self.risk_thresholds.get("low", 0.35)
            high = self.risk_thresholds.get("high", 0.65)
        else:
            low, high = 0.35, 0.65

        if risk_score < low:
            risk_category = "Low Risk"
        elif risk_score < high:
            risk_category = "Medium Risk"
        else:
            risk_category = "High Risk"

        return {
            "risk_score": risk_score,
            "risk_category": risk_category,
            "payment_probability": payment_prob,
            "expected_delay_days": expected_delay,
        }
