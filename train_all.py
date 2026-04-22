# train_all.py
# ─────────────────────────────────────────────────────────────────────────────
# One-command script: trains all 3 clients + runs server aggregation
# Usage: python train_all.py
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client1 import train_client1
from client2 import train_client2
from client3 import train_client3
from server import aggregate

print("\n" + "█" * 60)
print("  QUANTUM-SAFE FEDERATED ENSEMBLE — FULL TRAINING PIPELINE")
print("█" * 60 + "\n")

print("Step 1/4 ─ Training Client 1 (Hospital A)...")
acc1 = train_client1()

print("Step 2/4 ─ Training Client 2 (Hospital B)...")
acc2 = train_client2()

print("Step 3/4 ─ Training Client 3 (Hospital C)...")
acc3 = train_client3()

print("Step 4/4 ─ Server Aggregation (FedAvg + Ensemble)...")
aggregate()

print("\n" + "█" * 60)
print("  ✅  ALL DONE! Training pipeline complete.")
print(f"  Client 1 Acc: {acc1*100:.1f}%  |  Client 2 Acc: {acc2*100:.1f}%  |  Client 3 Acc: {acc3*100:.1f}%")
print("  🚀  Launch the app:  streamlit run app.py")
print("█" * 60 + "\n")
