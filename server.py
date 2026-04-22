# server.py
# ─────────────────────────────────────────────────────────────────────────────
# Federated Learning — Aggregation Server
#
# Simulates the central server in a federated learning system.
# Implements FedAvg (Federated Averaging) by:
#   1. Loading models from all clients
#   2. Computing averaged feature importances (proxy for weight averaging)
#   3. Training a lightweight meta-model (stacking) on combined soft predictions
#   4. Saving the aggregated ensemble for use in the Streamlit app
#
# ⚛️  "Quantum-Safe" Simulation:
#   In a real quantum-safe FL system, model updates would be encrypted with
#   post-quantum algorithms (e.g., CRYSTALS-Kyber). Here we simply average
#   the feature importances as a conceptual stand-in.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from feature_extractor import generate_dummy_dataset, TUMOR_CLASSES

# ── Paths ──────────────────────────────────────────────────────────────────
MODEL_DIR   = "model"
CLIENT_MODELS = [
    os.path.join(MODEL_DIR, "client1_model.pkl"),
    os.path.join(MODEL_DIR, "client2_model.pkl"),
    os.path.join(MODEL_DIR, "client3_model.pkl"),
]
CLIENT_IMPORTANCES = [
    os.path.join(MODEL_DIR, "client1_importances.npy"),
    os.path.join(MODEL_DIR, "client2_importances.npy"),
    os.path.join(MODEL_DIR, "client3_importances.npy"),
]

def check_clients_trained():
    """Make sure all client models exist before aggregation."""
    missing = [p for p in CLIENT_MODELS if not os.path.exists(p)]
    if missing:
        print("\n❌  ERROR: The following client models are missing:")
        for m in missing:
            print(f"   • {m}")
        print("\n   Please run the clients first:")
        print("     python client1.py")
        print("     python client2.py")
        print("     python client3.py")
        return False
    return True

def fedavg_importances():
    """
    FedAvg Step: Average feature importances across all clients.
    This simulates averaging model weights in a real FL system.
    """
    arrays = []
    for path in CLIENT_IMPORTANCES:
        if os.path.exists(path):
            arrays.append(np.load(path))

    if not arrays:
        return None

    # Simple average (FedAvg with equal client weights)
    averaged = np.mean(arrays, axis=0)
    return averaged

def build_ensemble_meta_model(client_models, X_val, y_val):
    """
    Stacking Ensemble:
    Each client model produces probability predictions (soft votes).
    A meta-model (Logistic Regression) learns to combine these.
    """
    # Collect soft predictions from each client model
    meta_features = []
    for model in client_models:
        proba = model.predict_proba(X_val)  # shape: (n_samples, n_classes)
        meta_features.append(proba)

    # Stack horizontally: [client1_probs | client2_probs | client3_probs]
    X_meta = np.hstack(meta_features)  # shape: (n_samples, n_clients * n_classes)

    # Train a Logistic Regression to combine predictions
    meta_model = LogisticRegression(max_iter=500, random_state=42)
    meta_model.fit(X_meta, y_val)
    return meta_model

def aggregate():
    print("=" * 60)
    print("  🌐  FEDERATED SERVER — Aggregation & Ensemble Building")
    print("=" * 60)

    # ── Step 1: Verify client models ──────────────────────────────
    if not check_clients_trained():
        return

    # ── Step 2: Load all client models ────────────────────────────
    print("\n[1/5] Loading client models...")
    client_models = []
    for i, path in enumerate(CLIENT_MODELS, 1):
        model = joblib.load(path)
        client_models.append(model)
        print(f"   ✅ Loaded Client {i} model: {type(model).__name__}")

    # ── Step 3: FedAvg — average feature importances ──────────────
    print("\n[2/5] Running FedAvg (averaging feature importances)...")
    avg_importances = fedavg_importances()
    if avg_importances is not None:
        np.save(os.path.join(MODEL_DIR, "fedavg_importances.npy"), avg_importances)
        print(f"   ✅ Averaged importances saved.")
        print(f"   ⚛️  Quantum-Safe simulation: importances averaged as proxy")
        print(f"       for post-quantum encrypted weight aggregation.")

    # ── Step 4: Build validation set for meta-model training ──────
    print("\n[3/5] Generating validation dataset for ensemble stacking...")
    X_val, y_val = generate_dummy_dataset(n_samples=400, seed=999)
    X_train_meta, X_test_meta, y_train_meta, y_test_meta = train_test_split(
        X_val, y_val, test_size=0.25, random_state=42, stratify=y_val
    )
    print(f"   • Meta-train: {len(X_train_meta)} | Meta-test: {len(X_test_meta)}")

    # ── Step 5: Build ensemble (stacking) ─────────────────────────
    print("\n[4/5] Building Ensemble Meta-Model (stacking)...")
    meta_model = build_ensemble_meta_model(client_models, X_train_meta, y_train_meta)

    # Evaluate ensemble
    meta_features_test = np.hstack([m.predict_proba(X_test_meta) for m in client_models])
    y_pred_ensemble = meta_model.predict(meta_features_test)
    acc = accuracy_score(y_test_meta, y_pred_ensemble)
    print(f"   ✅ Ensemble Accuracy: {acc * 100:.1f}%")

    # Per-class report
    print("\n   📊 Per-Class Classification Report:")
    report = classification_report(y_test_meta, y_pred_ensemble, target_names=TUMOR_CLASSES)
    for line in report.strip().split("\n"):
        print(f"      {line}")

    # ── Step 6: Save everything ────────────────────────────────────
    print("\n[5/5] Saving aggregated ensemble...")
    ensemble_bundle = {
        "client_models": client_models,
        "meta_model": meta_model,
        "classes": TUMOR_CLASSES,
        "ensemble_accuracy": acc,
        "n_clients": len(client_models),
    }
    joblib.dump(ensemble_bundle, os.path.join(MODEL_DIR, "ensemble_bundle.pkl"))
    print(f"   ✅ Saved: model/ensemble_bundle.pkl")

    print("\n" + "=" * 60)
    print(f"  🎉  Aggregation complete!")
    print(f"  📈  Final Ensemble Accuracy: {acc * 100:.1f}%")
    print(f"  🚀  Run 'streamlit run app.py' to launch the web app!")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    aggregate()
