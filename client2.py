# client2.py
# ─────────────────────────────────────────────────────────────────────────────
# Federated Learning — Client 2
# Simulates Hospital B training a local model on its own data slice.
# Uses a different ML algorithm (GradientBoosting) to add diversity.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from feature_extractor import generate_dummy_dataset, TUMOR_CLASSES

def train_client2():
    print("=" * 55)
    print("  🏥  CLIENT 2 — Hospital B  (Federated Node 2)")
    print("=" * 55)

    # ── 1. Generate local data (different seed = different distribution) ──
    print("\n[1/4] Generating local MRI dataset for Hospital B...")
    X, y = generate_dummy_dataset(n_samples=300, seed=2)   # seed=2 → unique data

    # Use last 60% to simulate a different, non-overlapping hospital dataset
    split = int(len(X) * 0.4)
    X, y = X[split:], y[split:]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y
    )
    print(f"   • Training samples : {len(X_train)}")
    print(f"   • Testing  samples : {len(X_test)}")

    # ── 2. Define the local model (different algorithm for diversity) ──
    print("\n[2/4] Training local Gradient Boosting model...")
    model = GradientBoostingClassifier(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.1,
        random_state=7
    )

    # ── 3. Train ───────────────────────────────────────────────────
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"   ✅ Local accuracy   : {acc * 100:.1f}%")

    # ── 4. Save model (simulate sending to server) ─────────────────
    print("\n[3/4] Saving model to model/client2_model.pkl ...")
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/client2_model.pkl")

    # Save feature importances for FedAvg aggregation
    importances = model.feature_importances_
    np.save("model/client2_importances.npy", importances)
    print(f"   ✅ Model saved successfully.")

    print("\n[4/4] Summary")
    print(f"   Client : Hospital B (Client 2)")
    print(f"   Model  : GradientBoostingClassifier (80 estimators)")
    print(f"   Accuracy : {acc * 100:.1f}%")
    print(f"   Classes  : {TUMOR_CLASSES}")
    print("\n  ✅ Client 2 training complete! Ready for aggregation.\n")

    return acc

if __name__ == "__main__":
    train_client2()
