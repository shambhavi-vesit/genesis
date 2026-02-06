import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

import json
import numpy as np
from src.quantum.qbel_model import QBELModel, create_behavioral_labels
from src.preprocessing.data_loader import load_csv
from src.preprocessing.scaler import scale_features

if __name__ == "__main__":
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = os.path.join(project_root, "data", "raw", "arthaIQ_company_layer_synth.csv")
    save_path = os.path.join(project_root, "data", "processed", "qbel_company_params.npy")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    print("=" * 80)
    print("TRAINING QUANTUM BEHAVIORAL ENCODING LAYER (QBEL) - COMPANY")
    print("=" * 80)
    print("\nLoading data...")
    df = load_csv(csv_path)

    # Behavioral features (interaction and payment patterns)
    features = [
        "current_dpd",
        "missed_emi_6m",
        "on_time_payment_ratio_12m",
        "dpd_trend_slope_30d",
        "response_rate",
        "broken_ptp_count_90d",
    ]

    # Save feature scaling params for inference
    feature_mins = df[features].min().tolist()
    feature_maxs = df[features].max().tolist()

    print("\nCreating supervised behavioral labels...")
    y_labels = create_behavioral_labels(df)

    # Optional subsampling for faster training
    rng = np.random.default_rng(42)
    sample_size = int(os.getenv("QBEL_SAMPLE_SIZE", "500"))
    if sample_size < len(df):
        sample_idx = rng.choice(len(df), size=sample_size, replace=False)
        df = df.iloc[sample_idx].reset_index(drop=True)
        y_labels = y_labels[sample_idx]
        print(f"\nUsing subsample of {sample_size} rows for faster training")

    X = scale_features(df, features)

    print("\nFeature statistics:")
    print(f"  Shape: {X.shape}")
    print(f"  Min: {X.min():.4f}, Max: {X.max():.4f}, Mean: {X.mean():.4f}")

    method = os.getenv("QBEL_METHOD", "SLSQP")
    steps = int(os.getenv("QBEL_STEPS", "200"))
    warmup_steps = int(os.getenv("QBEL_WARMUP_STEPS", "40"))
    restarts = int(os.getenv("QBEL_RESTARTS", "3"))
    warmup_size_default = min(200, len(X))
    warmup_size = int(os.getenv("QBEL_WARMUP_SIZE", str(warmup_size_default)))

    if warmup_size < len(X):
        warmup_idx = rng.choice(len(X), size=warmup_size, replace=False)
        X_warmup = X[warmup_idx]
        y_warmup = y_labels[warmup_idx]
    else:
        X_warmup = X
        y_warmup = y_labels

    print("\nTraining configuration:")
    print(f"  Optimizer: {method}")
    print(f"  Final steps: {steps}")
    print(f"  Warmup steps: {warmup_steps}")
    print(f"  Restarts: {restarts}")
    print(f"  Warmup size: {len(X_warmup)}")

    print("\nInitializing QBEL model (2 qubits, 3 layers for better capacity)...")

    best_params = None
    best_loss = float("inf")

    for restart in range(max(1, restarts)):
        qbel = QBELModel(n_qubits=2, n_layers=3, seed=42 + restart)
        if warmup_steps > 0:
            print(f"\nWarmup run {restart + 1}/{max(1, restarts)} ({warmup_steps} steps)...")
            qbel.train(X_warmup, steps=warmup_steps, y_labels=y_warmup, method=method)
        loss = qbel._loss_supervised(qbel.params, X, y_labels)
        print(f"Warmup loss {restart + 1}: {loss:.6f}")
        if loss < best_loss:
            best_loss = loss
            best_params = qbel.params.copy()

    qbel = QBELModel(n_qubits=2, n_layers=3, seed=42)
    if best_params is not None:
        qbel.params = best_params

    print(f"\nTraining with SUPERVISED learning ({steps} steps)...")
    print("This will learn to map company behavior to WILLING/CONSTRAINED/AVOIDANT states\n")
    params = qbel.train(X, steps=steps, y_labels=y_labels, method=method)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, params)

    meta_path = os.path.join(project_root, "data", "processed", "qbel_company_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_qubits": 2,
                "n_layers": 3,
                "feature_cols": features,
                "feature_mins": feature_mins,
                "feature_maxs": feature_maxs,
            },
            f,
            indent=2,
        )

    print(f"\nQuantum parameters saved to {save_path}")
    print(f"QBEL metadata saved to {meta_path}")
    print("QBEL training complete!")
    print("\n" + "=" * 80)
