# client1.py
# ─────────────────────────────────────────────────────────────────────────────
# Federated Learning — Client 1
# Simulates Hospital A training a local model on its own data slice.
# In real federated learning, raw data never leaves this client.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from feature_extractor import generate_dummy_dataset, TUMOR_CLASSES

def train_client1():
    print("=" * 55)
    print("  🏥  CLIENT 1 — Hospital A  (Federated Node 1)")
    print("=" * 55)

    # ── 1. Generate local data (Client 1 sees only its own slice) ──
    print("\n[1/4] Generating local MRI dataset for Hospital A...")
    X, y = generate_dummy_dataset(n_samples=300, seed=1)   # seed=1 → unique data

    # Use only the first 60% of data to simulate a partial hospital dataset
    split = int(len(X) * 0.6)
    X, y = X[:split], y[:split]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   • Training samples : {len(X_train)}")
    print(f"   • Testing  samples : {len(X_test)}")

    # ── 2. Define the local model ──────────────────────────────────
    print("\n[2/4] Training local Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=80,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    # ── 3. Train ───────────────────────────────────────────────────
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"   ✅ Local accuracy   : {acc * 100:.1f}%")

    # ── 4. Save model weights (simulate sending to server) ─────────
    print("\n[3/4] Saving model to model/client1_model.pkl ...")
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/client1_model.pkl")

    # Save feature importances (used in FedAvg aggregation)
    importances = model.feature_importances_
    np.save("model/client1_importances.npy", importances)
    print(f"   ✅ Model saved successfully.")

    print("\n[4/4] Summary")
    print(f"   Client : Hospital A (Client 1)")
    print(f"   Model  : RandomForestClassifier (80 trees)")
    print(f"   Accuracy : {acc * 100:.1f}%")
    print(f"   Classes  : {TUMOR_CLASSES}")
    print("\n  ✅ Client 1 training complete! Ready for aggregation.\n")

    return acc

if __name__ == "__main__":
    train_client1()
