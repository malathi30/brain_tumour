# client3.py
# ─────────────────────────────────────────────────────────────────────────────
# Federated Learning — Client 3
# Simulates Hospital C using an Extra Trees classifier.
# Adds a third node with yet another data distribution.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from feature_extractor import generate_dummy_dataset, TUMOR_CLASSES

def train_client3():
    print("=" * 55)
    print("  🏥  CLIENT 3 — Hospital C  (Federated Node 3)")
    print("=" * 55)

    # ── 1. Generate local data ─────────────────────────────────────
    print("\n[1/4] Generating local MRI dataset for Hospital C...")
    X, y = generate_dummy_dataset(n_samples=400, seed=3)   # More samples for variety

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=99, stratify=y
    )
    print(f"   • Training samples : {len(X_train)}")
    print(f"   • Testing  samples : {len(X_test)}")

    # ── 2. Train an Extra Trees model ──────────────────────────────
    print("\n[2/4] Training local Extra Trees model...")
    model = ExtraTreesClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=99,
        n_jobs=-1
    )

    # ── 3. Fit & evaluate ──────────────────────────────────────────
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"   ✅ Local accuracy   : {acc * 100:.1f}%")

    # ── 4. Save model ──────────────────────────────────────────────
    print("\n[3/4] Saving model to model/client3_model.pkl ...")
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/client3_model.pkl")

    importances = model.feature_importances_
    np.save("model/client3_importances.npy", importances)
    print(f"   ✅ Model saved successfully.")

    print("\n[4/4] Summary")
    print(f"   Client : Hospital C (Client 3)")
    print(f"   Model  : ExtraTreesClassifier (100 trees)")
    print(f"   Accuracy : {acc * 100:.1f}%")
    print(f"   Classes  : {TUMOR_CLASSES}")
    print("\n  ✅ Client 3 training complete! Ready for aggregation.\n")

    return acc

if __name__ == "__main__":
    train_client3()
