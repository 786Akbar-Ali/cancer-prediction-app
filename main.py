import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Cancer Prediction", page_icon="🔬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: #0d1117;
    color: #e6edf3;
}
.stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #8b949e;
    font-weight: 600;
    padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: #00f5d4 !important;
    color: #0d1117 !important;
}
.stSlider > div > div > div > div {
    background: #00f5d4 !important;
}
div.stButton > button {
    background: linear-gradient(90deg, #00f5d4, #00b4d8);
    color: #0d1117;
    font-weight: 700;
    font-size: 1.1rem;
    border: none;
    border-radius: 12px;
    width: 100%;
    padding: 0.8rem;
    margin-top: 1rem;
    letter-spacing: 1px;
}
div.stButton > button:hover {
    opacity: 0.9;
    transform: scale(1.01);
}
.header-box {
    background: linear-gradient(135deg, #161b22, #1f2937);
    border: 1px solid #30363d;
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin-bottom: 2rem;
}
.header-box h1 {
    color: #00f5d4;
    font-size: 2.8rem;
    margin: 0;
}
.header-box p {
    color: #8b949e;
    font-size: 1rem;
    margin-top: 0.4rem;
}
.result-malignant {
    background: linear-gradient(135deg, #2d1b1b, #3d1f1f);
    border: 2px solid #ff4d4d;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-benign {
    background: linear-gradient(135deg, #1b2d1b, #1f3d1f);
    border: 2px solid #00f5d4;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-title {
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.tip-box {
    background: #161b22;
    border-left: 4px solid #00f5d4;
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
    color: #c9d1d9;
    font-size: 0.88rem;
}

/* ✅ FIX: Slider label colors */
label, .stSlider label, div[data-testid="stSlider"] label,
div[data-testid="stSlider"] p, .stSlider p {
    color: #ffffff !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* ✅ FIX: Section heading colors */
h3 {
    color: #00f5d4 !important;
    font-size: 1.1rem !important;
    margin-bottom: 1rem !important;
}

/* ✅ FIX: General text visibility */
p, span, div {
    color: #e6edf3;
}

hr {
    border-color: #30363d;
}
</style>
""", unsafe_allow_html=True)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Header
st.markdown("""
<div class="header-box">
    <h1>🔬 Cancer Prediction App</h1>
    <p>AI-powered breast cancer diagnosis · Logistic Regression Model · 30 Clinical Features</p>
</div>
""", unsafe_allow_html=True)

# Tip
st.markdown("""
<div class="tip-box">
    💡 <strong>How to use:</strong> Adjust the sliders in each tab to match patient data, then click <strong>Predict Diagnosis</strong> at the bottom.
</div>
""", unsafe_allow_html=True)

# Feature ranges (min, max, default)
feature_config = {
    'mean radius':            (6.0,    30.0,   14.0),
    'mean texture':           (9.0,    40.0,   19.0),
    'mean perimeter':         (40.0,   190.0,  92.0),
    'mean area':              (140.0,  2500.0, 655.0),
    'mean smoothness':        (0.05,   0.17,   0.10),
    'mean compactness':       (0.02,   0.35,   0.10),
    'mean concavity':         (0.0,    0.43,   0.09),
    'mean concave points':    (0.0,    0.20,   0.05),
    'mean symmetry':          (0.1,    0.3,    0.18),
    'mean fractal dimension': (0.05,   0.1,    0.06),
    'radius error':           (0.1,    2.9,    0.4),
    'texture error':          (0.3,    4.9,    1.2),
    'perimeter error':        (0.7,    22.0,   2.9),
    'area error':             (6.0,    543.0,  40.0),
    'smoothness error':       (0.001,  0.03,   0.007),
    'compactness error':      (0.002,  0.14,   0.025),
    'concavity error':        (0.0,    0.40,   0.032),
    'concave points error':   (0.0,    0.05,   0.012),
    'symmetry error':         (0.007,  0.08,   0.02),
    'fractal dimension error':(0.0008, 0.03,   0.004),
    'worst radius':           (7.0,    37.0,   16.0),
    'worst texture':          (12.0,   50.0,   25.0),
    'worst perimeter':        (50.0,   252.0,  107.0),
    'worst area':             (180.0,  4254.0, 880.0),
    'worst smoothness':       (0.07,   0.22,   0.13),
    'worst compactness':      (0.02,   1.06,   0.25),
    'worst concavity':        (0.0,    1.25,   0.27),
    'worst concave points':   (0.0,    0.29,   0.11),
    'worst symmetry':         (0.15,   0.66,   0.29),
    'worst fractal dimension':(0.05,   0.21,   0.08),
}

features = list(feature_config.keys())
inputs = []

tab1, tab2, tab3 = st.tabs(["📊  Mean Values", "📉  Error Values", "⚠️  Worst Values"])

with tab1:
    st.markdown("### 📊 Mean feature measurements from the cell nucleus")
    c1, c2 = st.columns(2)
    for i, f in enumerate(features[:10]):
        mn, mx, dv = feature_config[f]
        col = c1 if i % 2 == 0 else c2
        with col:
            inputs.append(st.slider(f.title(), min_value=mn, max_value=mx, value=dv, key=f))

with tab2:
    st.markdown("### 📉 Standard error of the cell nucleus measurements")
    c1, c2 = st.columns(2)
    for i, f in enumerate(features[10:20]):
        mn, mx, dv = feature_config[f]
        col = c1 if i % 2 == 0 else c2
        with col:
            inputs.append(st.slider(f.title(), min_value=mn, max_value=mx, value=dv, key=f))

with tab3:
    st.markdown("### ⚠️ Worst (largest) values of the cell nucleus measurements")
    c1, c2 = st.columns(2)
    for i, f in enumerate(features[20:]):
        mn, mx, dv = feature_config[f]
        col = c1 if i % 2 == 0 else c2
        with col:
            inputs.append(st.slider(f.title(), min_value=mn, max_value=mx, value=dv, key=f))

st.markdown("---")

if st.button("🔍 PREDICT DIAGNOSIS"):
    input_data = np.array([inputs])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    proba = model.predict_proba(input_scaled)[0]

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if prediction[0] == 1:
            st.markdown(f"""
            <div class="result-malignant">
                <div class="result-title" style="color:#ff4d4d">🔴 Malignant</div>
                <p style="color:#ffaaaa">High risk detected — please consult a specialist immediately.</p>
                <p style="color:#8b949e;font-size:0.9rem">Confidence: {proba[1]*100:.1f}%</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-benign">
                <div class="result-title" style="color:#00f5d4">🟢 Benign</div>
                <p style="color:#aaffee">Low risk detected — results appear healthy.</p>
                <p style="color:#8b949e;font-size:0.9rem">Confidence: {proba[0]*100:.1f}%</p>
            </div>""", unsafe_allow_html=True)