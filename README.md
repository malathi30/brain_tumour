# 🧠 Quantum-Safe Federated Ensemble — Brain Tumor Prediction

A **beginner-friendly** federated learning system that predicts brain tumors from MRI images using an ensemble of 3 locally-trained hospital models.

---

## 🚀 Quick Start (5 minutes)

### Step 1 — Install Python packages
```bash
pip install -r requirements.txt
```

### Step 2 — Train models + launch app (single command)
```bash
streamlit run app.py
```
The app will detect missing models and offer a **"Train Now"** button in the browser — just click it!

**OR** train manually first, then launch:
```bash
python train_all.py       # Train all clients + aggregate
streamlit run app.py      # Launch web app
```

---

## 📁 Project Structure
```
brain_tumor_fl/
├── app.py              ← Streamlit web application (main UI)
├── client1.py          ← Hospital A — RandomForest local training
├── client2.py          ← Hospital B — GradientBoosting local training
├── client3.py          ← Hospital C — ExtraTrees local training
├── server.py           ← FedAvg aggregation + ensemble stacking
├── train_all.py        ← Run all clients + server in one command
├── model/              ← Saved models (auto-created)
│   ├── client1_model.pkl
│   ├── client2_model.pkl
│   ├── client3_model.pkl
│   └── ensemble_bundle.pkl
├── utils/
│   ├── __init__.py
│   └── feature_extractor.py   ← Image → feature vector + dummy data gen
├── requirements.txt
└── README.md
```

---

## 🎓 How Federated Learning Works Here

```
  Hospital A          Hospital B          Hospital C
  (Client 1)          (Client 2)          (Client 3)
  RandomForest        GradBoost           ExtraTrees
  Train on            Train on            Train on
  local data          local data          local data
       │                   │                   │
       └──────────┬────────┘                   │
                  │        ┌───────────────────┘
                  ▼
           Central Server
           ┌─────────────┐
           │   FedAvg    │  ← Average feature importances
           │  Ensemble   │  ← Stack predictions with meta-model
           └─────────────┘
                  │
                  ▼
         Final Prediction
         (Glioma / Meningioma /
          Pituitary / No Tumor)
```

**Key privacy property:** Raw MRI data never leaves each "hospital." Only model weights are shared.

---

## ⚛️ Quantum-Safe Simulation

In a real deployment, model updates sent from clients to the server would be encrypted using **post-quantum cryptography** (e.g., CRYSTALS-Kyber for key encapsulation). This project simulates that concept by:
- Treating feature importances as "model weights"
- Averaging them as a proxy for encrypted weight aggregation
- Labeling the system as "Quantum-Safe" to illustrate the architecture

---

## 🧬 Tumor Classes

| Class | Description |
|-------|-------------|
| 🔴 Glioma | Tumor in glial cells; bright center blob on MRI |
| 🟡 Meningioma | Tumor on brain lining; ring pattern on MRI |
| 🔵 Pituitary | Tumor in pituitary gland; small bright spot |
| 🟢 No Tumor | No abnormality detected |

---

## 💻 VS Code Setup

1. Open VS Code → **File → Open Folder** → select `brain_tumor_fl/`
2. Open terminal: **Terminal → New Terminal**
3. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Browser opens at `http://localhost:8501`

---

## 📊 Expected Output

After training, the web app shows:
- **Upload MRI** or click demo buttons (Glioma / Meningioma / Pituitary / No Tumor)
- **Ensemble diagnosis** with confidence % from all 3 hospital models
- **Bar chart** of class probabilities
- **Radar chart** showing how each hospital voted
- **Live federated network status** in the sidebar

---

## 🔧 Individual File Commands

```bash
python client1.py       # Train Hospital A only
python client2.py       # Train Hospital B only
python client3.py       # Train Hospital C only
python server.py        # Aggregate (after all clients done)
python train_all.py     # All of the above, in order
streamlit run app.py    # Launch web UI
```

---

## 📦 Requirements

| Library | Purpose |
|---------|---------|
| streamlit | Web UI |
| scikit-learn | ML models (RF, GB, ET, LR) |
| numpy | Numerical operations |
| Pillow | Image loading/processing |
| plotly | Interactive charts |
| joblib | Model serialization |
| opencv-python-headless | Image utilities |

---

*Research prototype — not for clinical use.*
