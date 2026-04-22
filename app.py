# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Quantum-Safe Federated Ensemble — Brain Tumor Prediction
# Streamlit Web Application
#
# Run: streamlit run app.py
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import time

from feature_extractor import extract_features, TUMOR_CLASSES

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroScan FL | Brain Tumor Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root & Background ─────────────────────── */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1528 50%, #0a1020 100%);
    min-height: 100vh;
}

/* ── Header Banner ────────────────────────── */
.hero-header {
    background: linear-gradient(135deg, #1a1f3a 0%, #0f1629 100%);
    border: 1px solid rgba(99, 179, 237, 0.25);
    border-radius: 20px;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at center, rgba(99,179,237,0.06) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 0;
    letter-spacing: -0.02em;
}
.hero-title span { color: #63b3ed; }
.hero-subtitle {
    color: #718096;
    margin-top: 0.5rem;
    font-size: 1rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.05em;
}
.badge {
    display: inline-block;
    background: rgba(99,179,237,0.12);
    border: 1px solid rgba(99,179,237,0.3);
    color: #63b3ed;
    font-size: 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    margin: 0.2rem;
    letter-spacing: 0.08em;
}

/* ── Cards ────────────────────────────────── */
.card {
    background: rgba(26, 32, 58, 0.8);
    border: 1px solid rgba(99, 179, 237, 0.15);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}
.card-title {
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    color: #63b3ed;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
    border-bottom: 1px solid rgba(99,179,237,0.15);
    padding-bottom: 0.5rem;
}

/* ── Prediction Result ───────────────────── */
.prediction-box {
    background: linear-gradient(135deg, rgba(56,189,248,0.08), rgba(99,179,237,0.04));
    border: 1px solid rgba(99,179,237,0.35);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1.5rem 0;
    box-shadow: 0 0 40px rgba(99,179,237,0.06);
}
.prediction-label {
    font-size: 2.2rem;
    font-weight: 700;
    color: #63b3ed;
    letter-spacing: -0.02em;
}
.prediction-sublabel {
    color: #718096;
    font-size: 0.85rem;
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}
.confidence-big {
    font-size: 3.5rem;
    font-weight: 700;
    color: #68d391;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -0.03em;
}
.warning-box {
    background: rgba(236, 201, 75, 0.08);
    border: 1px solid rgba(236, 201, 75, 0.3);
    border-radius: 12px;
    padding: 1rem 1.5rem;
    color: #f6e05e;
    font-size: 0.85rem;
    margin-top: 1rem;
}

/* ── Step Indicators ─────────────────────── */
.step-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin: 0.6rem 0;
    padding: 0.6rem 1rem;
    background: rgba(99,179,237,0.04);
    border-radius: 10px;
    border-left: 3px solid rgba(99,179,237,0.4);
}
.step-num {
    background: rgba(99,179,237,0.15);
    color: #63b3ed;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.step-text { color: #a0aec0; font-size: 0.88rem; }

/* ── Client Status Nodes ─────────────────── */
.node-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.7rem 1rem;
    background: rgba(16, 21, 40, 0.6);
    border-radius: 10px;
    margin: 0.4rem 0;
    border: 1px solid rgba(99,179,237,0.1);
}
.node-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #68d391;
    box-shadow: 0 0 8px rgba(104,211,145,0.6);
    flex-shrink: 0;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}
.node-name { color: #e2e8f0; font-size: 0.85rem; font-weight: 500; }
.node-type { color: #718096; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace; margin-left: auto; }

/* ── Sidebar ─────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1220 0%, #0a0e1a 100%);
    border-right: 1px solid rgba(99,179,237,0.12);
}

/* ── Upload area ─────────────────────────── */
[data-testid="stFileUploader"] {
    background: rgba(26, 32, 58, 0.5) !important;
    border: 2px dashed rgba(99, 179, 237, 0.3) !important;
    border-radius: 14px !important;
}

/* ── Metric cards ────────────────────────── */
[data-testid="metric-container"] {
    background: rgba(26, 32, 58, 0.6);
    border: 1px solid rgba(99,179,237,0.15);
    border-radius: 12px;
    padding: 1rem;
}

/* ── Divider ─────────────────────────────── */
hr { border-color: rgba(99,179,237,0.12) !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_ensemble():
    """Load the trained ensemble bundle from disk."""
    bundle_path = os.path.join("model", "ensemble_bundle.pkl")
    if not os.path.exists(bundle_path):
        return None
    return joblib.load(bundle_path)


def predict_with_ensemble(bundle, image: Image.Image):
    """
    Run inference using the federated ensemble.
    Returns:
        final_class (str), confidence (float), all_probas (list of arrays)
    """
    client_models = bundle["client_models"]
    meta_model = bundle["meta_model"]

    features = extract_features(image).reshape(1, -1)

    # Each client produces probability estimates
    client_probas = []
    for model in client_models:
        proba = model.predict_proba(features)[0]
        client_probas.append(proba)

    # Stack for meta-model
    X_meta = np.hstack([p.reshape(1, -1) for p in client_probas])
    final_proba = meta_model.predict_proba(X_meta)[0]
    final_class_idx = np.argmax(final_proba)
    final_class = TUMOR_CLASSES[final_class_idx]
    confidence = float(final_proba[final_class_idx])

    return final_class, confidence, client_probas, final_proba


def make_confidence_bar_chart(final_proba, classes):
    """Plotly horizontal bar chart for class probabilities."""
    colors = ["#63b3ed", "#68d391", "#f6ad55", "#fc8181"]
    fig = go.Figure(go.Bar(
        x=final_proba * 100,
        y=classes,
        orientation="h",
        marker=dict(
            color=colors[:len(classes)],
            line=dict(color="rgba(255,255,255,0.05)", width=1),
        ),
        text=[f"{p*100:.1f}%" for p in final_proba],
        textposition="outside",
        textfont=dict(color="#a0aec0", size=13, family="JetBrains Mono"),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 110],
            tickfont=dict(color="#718096", family="JetBrains Mono", size=11),
            gridcolor="rgba(99,179,237,0.08)",
            title_text="Probability (%)",
            title_font=dict(color="#718096", size=11),
        ),
        yaxis=dict(
            tickfont=dict(color="#e2e8f0", size=13, family="Space Grotesk"),
            gridcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=0, r=60, t=10, b=10),
        height=200,
        showlegend=False,
    )
    return fig


def make_radar_chart(client_probas, classes):
    """Radar chart showing each client's confidence distribution."""
    fig = go.Figure()
    colors = ["#63b3ed", "#68d391", "#f6ad55"]
    names = ["Hospital A", "Hospital B", "Hospital C"]

    for i, proba in enumerate(client_probas):
        values = list(proba) + [proba[0]]
        theta = classes + [classes[0]]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=theta,
            fill="toself",
            name=names[i],
            line=dict(color=colors[i], width=2),
            fillcolor="rgba(99,179,237,0.2)",
            opacity=0.8,
        ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickfont=dict(color="#718096", size=9),
                gridcolor="rgba(99,179,237,0.1)",
                linecolor="rgba(99,179,237,0.15)",
            ),
            angularaxis=dict(
                tickfont=dict(color="#e2e8f0", size=12, family="Space Grotesk"),
                gridcolor="rgba(99,179,237,0.1)",
                linecolor="rgba(99,179,237,0.15)",
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            font=dict(color="#a0aec0", size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=20, r=20, t=20, b=20),
        height=280,
    )
    return fig


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:2.5rem'>🧠</div>
        <div style='color:#63b3ed; font-family:JetBrains Mono; font-size:0.75rem; letter-spacing:0.15em; margin-top:0.3rem;'>
            NEUROSCAN FL
        </div>
        <div style='color:#4a5568; font-size:0.7rem; margin-top:0.2rem;'>
            v1.0.0 · Quantum-Safe Edition
        </div>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    st.markdown("**🌐 Federated Network Status**")

    bundle = load_ensemble()
    if bundle:
        node_info = [
            ("Hospital A", "RandomForest"),
            ("Hospital B", "GradientBoosting"),
            ("Hospital C", "ExtraTrees"),
        ]
        for name, algo in node_info:
            st.markdown(f"""
            <div class="node-row">
                <div class="node-dot"></div>
                <div>
                    <div class="node-name">{name}</div>
                    <div class="node-type">{algo}</div>
                </div>
                <div style="margin-left:auto; color:#68d391; font-size:0.75rem; font-family:JetBrains Mono;">ONLINE</div>
            </div>
            """, unsafe_allow_html=True)
        
    else:
        st.markdown("""
        <div style="padding:1rem; background:rgba(252,129,74,0.08); border:1px solid rgba(252,129,74,0.3);
             border-radius:10px; color:#fc8181; font-size:0.82rem; text-align:center;">
            ⚠️ Models not trained yet.<br>Run <code>python train_all.py</code> first.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📖 How It Works**")
    steps = [
        ("01", "3 hospitals train local models"),
        ("02", "Server aggregates via FedAvg"),
        ("03", "Ensemble stacking combines votes"),
        ("04", "Upload MRI → get prediction"),
    ]
    for num, text in steps:
        st.markdown(f"""
        <div class="step-row">
            <div class="step-num">{num}</div>
            <div class="step-text">{text}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='color:#4a5568; font-size:0.72rem; text-align:center; padding:0.5rem 0;'>
        ⚛️ Quantum-Safe Simulation<br>
        🔒 No raw data ever shared<br>
        🤖 Federated · Private · Ensemble
    </div>
    """, unsafe_allow_html=True)


# ── Main Content ─────────────────────────────────────────────────────────────

# Hero header
st.markdown("""
<div class="hero-header">
    <div class="hero-title">🧠 <span>NeuroScan</span> Federated Learning</div>
    <div class="hero-subtitle">Quantum-Safe · Privacy-Preserving · Multi-Hospital Ensemble</div>
    <div style="margin-top:1rem;">
        <span class="badge">⚛️ QS-SIMULATION</span>
        <span class="badge">🌐 FEDERATED</span>
        <span class="badge">🧬 ENSEMBLE</span>
        <span class="badge">🔒 PRIVACY-FIRST</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Training section (if models not ready) ────────────────────────────────────
bundle = load_ensemble()

if bundle is None:
    st.warning("⚠️ **Models not found.** Click the button below to train all clients and aggregate automatically.")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Train Federated System Now", use_column_width=True, type="primary"):
            with st.spinner("Training federated system... This takes ~30 seconds."):
                # Import and run training inline
                progress = st.progress(0, text="Starting training pipeline...")

                import importlib, sys as _sys

                progress.progress(10, "Training Client 1 — Hospital A (RandomForest)...")
                from client1 import train_client1
                train_client1()

                progress.progress(40, "Training Client 2 — Hospital B (GradientBoosting)...")
                from client2 import train_client2
                train_client2()

                progress.progress(70, "Training Client 3 — Hospital C (ExtraTrees)...")
                from client3 import train_client3
                train_client3()

                progress.progress(90, "Server aggregation — FedAvg + Ensemble stacking...")
                from server import aggregate
                aggregate()

                progress.progress(100, "✅ Done!")
                time.sleep(0.5)

            st.success("✅ Training complete! Refreshing...")
            st.cache_resource.clear()
            st.rerun()

    st.stop()

# ── Upload + Predict ──────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 1], gap="large")

with col_left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📤 Upload MRI Image</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload an MRI scan (JPG, PNG, BMP, or any image)",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        help="Upload a brain MRI image. If you don't have one, use the demo generator below.",
    )

    # Demo image generator
    st.markdown("**Or generate a demo MRI:**")
    demo_cols = st.columns(4)
    demo_choice = None
    with demo_cols[0]:
        if st.button("🔴 Glioma"):
            demo_choice = 0
    with demo_cols[1]:
        if st.button("🟡 Menin."):
            demo_choice = 1
    with demo_cols[2]:
        if st.button("🔵 Pituit."):
            demo_choice = 2
    with demo_cols[3]:
        if st.button("🟢 None"):
            demo_choice = 3

    # Build demo image if requested
    if demo_choice is not None:
        from feature_extractor import generate_dummy_dataset
        import random
        np.random.seed(random.randint(0, 9999))
        base = np.random.rand(64, 64) * 0.25
        if demo_choice == 0:
            cx, cy = 32, 32
            for i in range(64):
                for j in range(64):
                    d = np.sqrt((i-cx)**2 + (j-cy)**2)
                    if d < 16:
                        base[i, j] += 0.7 - d * 0.03
        elif demo_choice == 1:
            cx, cy = 32, 32
            for i in range(64):
                for j in range(64):
                    d = np.sqrt((i-cx)**2 + (j-cy)**2)
                    if 12 < d < 22:
                        base[i, j] += 0.65
        elif demo_choice == 2:
            base[24:40, 24:40] += 0.8
        else:
            base += 0.15

        base = np.clip(base, 0, 1)
        demo_img = Image.fromarray((base * 255).astype(np.uint8)).convert("RGB")
        st.session_state["demo_img"] = demo_img
        st.session_state["demo_label"] = TUMOR_CLASSES[demo_choice]

    st.markdown("</div>", unsafe_allow_html=True)

    # Display image
    active_image = None
    if uploaded_file is not None:
        active_image = Image.open(uploaded_file).convert("RGB")
        st.image(active_image, caption="Uploaded MRI Scan", use_column_width=True)
    elif "demo_img" in st.session_state:
        active_image = st.session_state["demo_img"]
        st.image(active_image, caption=f"Demo: {st.session_state['demo_label']}", use_column_width=True)


with col_right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🔬 Federated Ensemble Prediction</div>', unsafe_allow_html=True)

    if active_image is None:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#4a5568;">
            <div style="font-size:3rem; margin-bottom:1rem;">🖼️</div>
            <div style="font-size:0.9rem;">Upload an MRI image or click a demo<br>button to see predictions here.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Running federated ensemble inference..."):
            time.sleep(0.4)  # Slight delay for UX
            final_class, confidence, client_probas, final_proba = predict_with_ensemble(bundle, active_image)

        # Tumor color mapping
        tumor_colors = {
            "Glioma": "#fc8181",
            "Meningioma": "#f6ad55",
            "Pituitary": "#63b3ed",
            "No Tumor": "#68d391",
        }
        tumor_emojis = {
            "Glioma": "🔴",
            "Meningioma": "🟡",
            "Pituitary": "🔵",
            "No Tumor": "🟢",
        }
        color = tumor_colors.get(final_class, "#63b3ed")
        emoji = tumor_emojis.get(final_class, "🔬")

        st.markdown(f"""
        <div class="prediction-box">
            <div class="prediction-sublabel">ENSEMBLE DIAGNOSIS</div>
            <div class="prediction-label" style="color:{color};">{emoji} {final_class}</div>
            <div style="margin:1.2rem 0 0.3rem;">
                <div class="confidence-big" style="color:{color};">{confidence*100:.1f}%</div>
                <div class="prediction-sublabel">Confidence Score</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Individual client predictions
        st.markdown("**🏥 Client Model Votes**")
        client_names = ["Hospital A (RF)", "Hospital B (GB)", "Hospital C (ET)"]
        for i, (proba, name) in enumerate(zip(client_probas, client_names)):
            pred_idx = np.argmax(proba)
            pred_class = TUMOR_CLASSES[pred_idx]
            pred_conf = proba[pred_idx]
            c = tumor_colors.get(pred_class, "#63b3ed")
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:0.8rem; padding:0.5rem 0.8rem;
                 background:rgba(16,21,40,0.5); border-radius:8px; margin:0.3rem 0;
                 border-left:3px solid {c}40;">
                <div style="color:{c}; font-size:1rem;">{tumor_emojis.get(pred_class,'🔬')}</div>
                <div style="flex:1;">
                    <div style="color:#a0aec0; font-size:0.78rem; font-family:JetBrains Mono;">{name}</div>
                    <div style="color:{c}; font-size:0.88rem; font-weight:600;">{pred_class}</div>
                </div>
                <div style="color:{c}; font-family:JetBrains Mono; font-size:0.85rem; font-weight:600;">
                    {pred_conf*100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        

    st.markdown("</div>", unsafe_allow_html=True)


# ── Charts Section ────────────────────────────────────────────────────────────
if active_image is not None and 'final_proba' in dir():
    st.markdown("---")
    st.markdown("### 📊 Prediction Analytics")

    chart_col1, chart_col2 = st.columns(2, gap="large")

    with chart_col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">📈 Class Probability Distribution</div>', unsafe_allow_html=True)
        fig_bar = make_confidence_bar_chart(final_proba, TUMOR_CLASSES)
        st.plotly_chart(fig_bar, use_column_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">🕸️ Federated Client Consensus</div>', unsafe_allow_html=True)
        fig_radar = make_radar_chart(client_probas, TUMOR_CLASSES)
        st.plotly_chart(fig_radar, use_column_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

