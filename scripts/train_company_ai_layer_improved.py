import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

class ImprovedCompanyAILayer:
    """
    Improved Company AI Layer with better risk score calibration
    """

    def __init__(self):
        # Use Random Forest for better generalization
        self.risk_model = RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        self.prob_model = RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        self.time_model = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42
        )

        self.encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.drop_cols = []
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

    def train(self, data_path: str, save_path: str = "artha_company_ai_artifacts.pkl"):
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Training data not found: {data_path}")

        print(f"Loading training data from {data_path}")
        df = pd.read_csv(data_path)
        df = self.preprocess_dates(df)

        phone_col = "Phone Number" if "Phone Number" in df.columns else "Mobile Number"

        target_risk = "risk_score"
        target_prob = "prob_payment_30d_proxy"
        target_time = "avg_payment_delay_days_6m"

        self.drop_cols = [
            "company_id",
            "account_id",
            phone_col,
            "snapshot_date",
            "origination_date",
            "risk_bucket",
            target_risk,
            target_prob,
        ]

        if target_time in df.columns:
            self.drop_cols.append(target_time)

        # Encode categoricals
        categorical_cols = df.select_dtypes(include=["object"]).columns
        categorical_cols = [c for c in categorical_cols if c not in self.drop_cols]

        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = df[col].astype(str)
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le

        X = df.drop(columns=self.drop_cols, errors="ignore")
        self.feature_columns = X.columns.tolist()

        # Apply scaling for better model performance
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=self.feature_columns)

        print(f"Training on {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Risk Score Range: {df[target_risk].min():.3f} - {df[target_risk].max():.3f}")
        print(f"Risk Score Mean: {df[target_risk].mean():.3f} ± {df[target_risk].std():.3f}")

        if target_risk in df:
            self.risk_model.fit(X_scaled, df[target_risk])
            # Print feature importance
            importances = self.risk_model.feature_importances_
            top_features = sorted(zip(self.feature_columns, importances),
                                key=lambda x: x[1], reverse=True)[:10]
            print("\nTop 10 features for risk prediction:")
            for feat, imp in top_features:
                print(f"  {feat}: {imp:.4f}")

        if target_prob in df:
            self.prob_model.fit(X_scaled, df[target_prob])

        if target_time in df:
            self.time_model.fit(X_scaled, df[target_time])

        joblib.dump(
            {
                "risk_model": self.risk_model,
                "prob_model": self.prob_model,
                "time_model": self.time_model,
                "encoders": self.encoders,
                "scaler": self.scaler,
                "feature_columns": self.feature_columns,
                "drop_cols": self.drop_cols,
                "use_scaling": self.use_scaling,
            },
            save_path,
        )

        print(f"\n✅ Improved Company AI layer trained and saved to {save_path}")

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
        self.use_scaling = artifacts.get("use_scaling", True)

        print("Models loaded successfully.")

    def predict(self, new_data):
        """
        Predicts AI signals for a single company.
        """
        if isinstance(new_data, dict):
            df = pd.DataFrame([new_data])
        else:
            df = new_data.copy()

        df = self.preprocess_dates(df)

        # Encode categoricals safely
        for col, le in self.encoders.items():
            if col in df.columns:
                df[col] = df[col].astype(str)
                df[col] = df[col].apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else 0
                )

        # Ensure feature alignment
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0

        X = df[self.feature_columns]

        # Apply scaling
        if self.use_scaling:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X

        risk_score = float(self.risk_model.predict(X_scaled)[0])
        # Clip to valid range
        risk_score = np.clip(risk_score, 0.0, 1.0)

        try:
            payment_prob = float(self.prob_model.predict(X_scaled)[0])
            payment_prob = np.clip(payment_prob, 0.0, 1.0)
        except Exception:
            payment_prob = 0.5

        try:
            expected_delay = float(self.time_model.predict(X_scaled)[0])
            expected_delay = max(0.0, expected_delay)
        except Exception:
            expected_delay = 15.0

        # Improved risk categorization with better thresholds
        if risk_score < 0.35:
            risk_category = "Low Risk"
        elif risk_score < 0.65:
            risk_category = "Medium Risk"
        else:
            risk_category = "High Risk"

        return {
            "risk_score": risk_score,
            "risk_category": risk_category,
            "payment_probability": payment_prob,
            "expected_delay_days": expected_delay,
        }


if __name__ == "__main__":
    ai_layer = ImprovedCompanyAILayer()

    csv_path = "data/raw/arthaIQ_company_layer_synth.csv"
    model_path = "artha_company_ai_artifacts.pkl"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path}")

    print("=" * 80)
    print("TRAINING IMPROVED COMPANY AI LAYER")
    print("=" * 80)
    ai_layer.train(csv_path, save_path=model_path)

    # Validate on training data
    print("\n" + "=" * 80)
    print("VALIDATION ON SAMPLE DATA")
    print("=" * 80)
    df = pd.read_csv(csv_path)
    sample_indices = [0, len(df)//4, len(df)//2, 3*len(df)//4, len(df)-1]

    for idx in sample_indices:
        row = df.iloc[idx].to_dict()
        prediction = ai_layer.predict(row)
        print(f"\nSample {idx}:")
        print(f"  True Risk Score: {row['risk_score']:.4f}")
        print(f"  Predicted Risk Score: {prediction['risk_score']:.4f}")
        print(f"  True Risk Bucket: {row['risk_bucket']}")
        print(f"  Predicted Risk Category: {prediction['risk_category']}")

    print("\n✅ Company AI Layer training complete!")
    print(f"✅ Model saved to: {model_path}")
