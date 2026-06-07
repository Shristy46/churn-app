"""
================================================
  Customer Churn Prediction — Streamlit App
  Model : RandomForestClassifier (your notebook)
  Run   : streamlit run app.py
================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0a0d14;
    color: #e8eaf0;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem; }

.hero-bar {
    background: linear-gradient(135deg, #0f1624 0%, #1a2340 50%, #0f1624 100%);
    border: 1px solid #1e2d4a;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    background: linear-gradient(90deg, #63b3ed, #76e4f7, #9f7aea);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0; line-height: 1.1;
}
.hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: #4a6080;
    margin-top: 0.4rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #4a6080;
    border-left: 2px solid #63b3ed;
    padding-left: 0.6rem;
    margin-bottom: 1rem;
    margin-top: 1.5rem;
}
.result-safe {
    background: linear-gradient(135deg, #0a1f14, #0d2418);
    border: 1.5px solid #2d6a4f;
    border-radius: 16px;
    padding: 2rem; text-align: center;
}
.result-danger {
    background: linear-gradient(135deg, #1f0a0a, #2a0d0d);
    border: 1.5px solid #c53030;
    border-radius: 16px;
    padding: 2rem; text-align: center;
}
.result-title { font-size: 1.8rem; font-weight: 800; margin-bottom: 0.3rem; }
.result-safe   .result-title { color: #68d391; }
.result-danger .result-title { color: #fc8181; }
.result-prob {
    font-family: 'Space Mono', monospace;
    font-size: 3.5rem; font-weight: 700;
    line-height: 1; margin: 0.5rem 0;
}
.result-safe   .result-prob { color: #48bb78; }
.result-danger .result-prob { color: #f56565; }
.result-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem; letter-spacing: 0.1em;
    text-transform: uppercase; opacity: 0.6;
}
.badge {
    display: inline-block; padding: 0.25rem 0.8rem;
    border-radius: 99px; font-family: 'Space Mono', monospace;
    font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.08em; text-transform: uppercase; margin-top: 0.8rem;
}
.badge-low      { background:#1a3a2a; color:#68d391; border:1px solid #2d6a4f; }
.badge-medium   { background:#3a2e1a; color:#f6e05e; border:1px solid #6a522d; }
.badge-high     { background:#3a1a1a; color:#fc8181; border:1px solid #6a2d2d; }
.badge-critical { background:#2a0d1a; color:#f687b3; border:1px solid #6a1a3a; }

.insight-row {
    display: flex; align-items: center; gap: 0.8rem;
    padding: 0.6rem 0; border-bottom: 1px solid #1a2340; font-size: 0.88rem;
}
.insight-row:last-child { border-bottom: none; }
.insight-icon { font-size: 1.1rem; width: 1.5rem; text-align: center; }
.insight-text { flex: 1; color: #a0b0c8; }
.insight-val  { font-family: 'Space Mono', monospace; font-size: 0.78rem; color: #63b3ed; }
.metric-card {
    background: linear-gradient(135deg, #0f1624, #141e32);
    border: 1px solid #1e2d4a; border-radius: 12px;
    padding: 1.4rem 1.6rem; margin-bottom: 1rem;
}
.gauge-wrap { margin: 1.5rem 0; }
.gauge-bar-bg { background:#1a2340; border-radius:99px; height:10px; overflow:hidden; }
.gauge-bar-fill { height:100%; border-radius:99px; }
.gauge-labels {
    display:flex; justify-content:space-between;
    font-family:'Space Mono',monospace; font-size:0.65rem;
    color:#4a6080; margin-top:0.3rem;
}
section[data-testid="stSidebar"] {
    background: #0d1120 !important;
    border-right: 1px solid #1a2340;
}
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #2b6cb0, #3182ce) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; padding: 0.8rem 2rem !important;
    font-family: 'Syne', sans-serif !important; font-size: 1rem !important;
    font-weight: 700 !important; margin-top: 1rem !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3182ce, #4299e1) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(99,179,237,0.25) !important;
}
label, .stSelectbox label, .stSlider label {
    color: #7a90a8 !important; font-size: 0.82rem !important;
    font-family: 'Space Mono', monospace !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# ENCODING MAPS  (matches your LabelEncoder)
# Female=0, Male=1  |  No=0, Yes=1  etc.
# ─────────────────────────────────────────────
ENCODE = {
    'gender'          : {'Female': 0, 'Male': 1},
    'Partner'         : {'No': 0, 'Yes': 1},
    'Dependents'      : {'No': 0, 'Yes': 1},
    'PhoneService'    : {'No': 0, 'Yes': 1},
    'MultipleLines'   : {'No': 0, 'No phone service': 1, 'Yes': 2},
    'InternetService' : {'DSL': 0, 'Fiber optic': 1, 'No': 2},
    'OnlineSecurity'  : {'No': 0, 'No internet service': 1, 'Yes': 2},
    'OnlineBackup'    : {'No': 0, 'No internet service': 1, 'Yes': 2},
    'DeviceProtection': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'TechSupport'     : {'No': 0, 'No internet service': 1, 'Yes': 2},
    'StreamingTV'     : {'No': 0, 'No internet service': 1, 'Yes': 2},
    'StreamingMovies' : {'No': 0, 'No internet service': 1, 'Yes': 2},
    'Contract'        : {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
    'PaperlessBilling': {'No': 0, 'Yes': 1},
    'PaymentMethod'   : {
        'Bank transfer (automatic)' : 0,
        'Credit card (automatic)'   : 1,
        'Electronic check'          : 2,
        'Mailed check'              : 3,
    },
}

FEATURE_ORDER = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
    'MonthlyCharges', 'TotalCharges'
]


# ─────────────────────────────────────────────
# LOAD MODEL  (pickle, dictionary format)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    paths = [
        'customer_churn_model.pkl',
        'churn_model.pkl',
        os.path.join(os.path.dirname(__file__), 'customer_churn_model.pkl'),
    ]
    for p in paths:
        if os.path.exists(p):
            with open(p, 'rb') as f:
                data = pickle.load(f)
            # your model is saved as a dict: {"model": rfc, "features_names": [...]}
            if isinstance(data, dict):
                return data['model']
            return data   # fallback if saved directly
    return None

model = load_model()


# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-bar">
    <div class="hero-title">🔮 Churn Predictor</div>
    <div class="hero-sub">Random Forest · Telco Customer Intelligence · Real-time Inference</div>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("❌ Model file not found!")
    st.markdown("Make sure `customer_churn_model.pkl` is in the **same folder** as `app.py`")
    st.code("""
# Run this in your Jupyter notebook to save the model:
import pickle
model_data = {"model": rfc, "features_names": X.columns.tolist()}
with open("customer_churn_model.pkl", "wb") as f:
    pickle.dump(model_data, f)
    """)
    st.stop()
else:
    st.success("✅ Model loaded successfully!")


# ─────────────────────────────────────────────
# SIDEBAR — INPUT FORM
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="font-family:'Space Mono',monospace; font-size:0.7rem;
                letter-spacing:0.15em; text-transform:uppercase;
                color:#4a6080; padding-bottom:1rem;
                border-bottom:1px solid #1a2340; margin-bottom:1rem;">
        Customer Profile
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Demographics</div>', unsafe_allow_html=True)
    gender     = st.selectbox("Gender",     ['Female', 'Male'])
    senior     = st.selectbox("Senior Citizen", ['No', 'Yes'])
    partner    = st.selectbox("Partner",    ['No', 'Yes'])
    dependents = st.selectbox("Dependents", ['No', 'Yes'])

    st.markdown('<div class="section-label">Account</div>', unsafe_allow_html=True)
    tenure          = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
    total_charges   = st.number_input("Total Charges ($)", 0.0, 10000.0,
                                      float(monthly_charges * tenure))
    contract        = st.selectbox("Contract", ['Month-to-month', 'One year', 'Two year'])
    paperless       = st.selectbox("Paperless Billing", ['No', 'Yes'])
    payment         = st.selectbox("Payment Method", [
        'Bank transfer (automatic)', 'Credit card (automatic)',
        'Electronic check', 'Mailed check'
    ])

    st.markdown('<div class="section-label">Phone Service</div>', unsafe_allow_html=True)
    phone_service  = st.selectbox("Phone Service",   ['No', 'Yes'])
    multiple_lines = st.selectbox("Multiple Lines",  ['No', 'No phone service', 'Yes'])

    st.markdown('<div class="section-label">Internet Service</div>', unsafe_allow_html=True)
    internet          = st.selectbox("Internet Service",  ['DSL', 'Fiber optic', 'No'])
    online_security   = st.selectbox("Online Security",   ['No', 'No internet service', 'Yes'])
    online_backup     = st.selectbox("Online Backup",     ['No', 'No internet service', 'Yes'])
    device_protection = st.selectbox("Device Protection", ['No', 'No internet service', 'Yes'])
    tech_support      = st.selectbox("Tech Support",      ['No', 'No internet service', 'Yes'])
    streaming_tv      = st.selectbox("Streaming TV",      ['No', 'No internet service', 'Yes'])
    streaming_movies  = st.selectbox("Streaming Movies",  ['No', 'No internet service', 'Yes'])

    predict_btn = st.button("🔮  Predict Churn")


# ─────────────────────────────────────────────
# BUILD INPUT ROW  — encode exactly like notebook
# ─────────────────────────────────────────────
def build_input():
    raw = {
        'gender'          : gender,
        'SeniorCitizen'   : 1 if senior == 'Yes' else 0,
        'Partner'         : partner,
        'Dependents'      : dependents,
        'tenure'          : tenure,
        'PhoneService'    : phone_service,
        'MultipleLines'   : multiple_lines,
        'InternetService' : internet,
        'OnlineSecurity'  : online_security,
        'OnlineBackup'    : online_backup,
        'DeviceProtection': device_protection,
        'TechSupport'     : tech_support,
        'StreamingTV'     : streaming_tv,
        'StreamingMovies' : streaming_movies,
        'Contract'        : contract,
        'PaperlessBilling': paperless,
        'PaymentMethod'   : payment,
        'MonthlyCharges'  : monthly_charges,
        'TotalCharges'    : total_charges,
    }

    # Apply the same LabelEncoder mapping as your notebook
    encoded = {}
    for feat in FEATURE_ORDER:
        val = raw[feat]
        if feat in ENCODE:
            encoded[feat] = ENCODE[feat][val]
        else:
            encoded[feat] = val   # numeric — no encoding needed

    return pd.DataFrame([encoded])[FEATURE_ORDER]


def risk_label(prob):
    if prob < 0.2:  return 'Low Risk',    'badge-low'
    if prob < 0.5:  return 'Medium Risk', 'badge-medium'
    if prob < 0.7:  return 'High Risk',   'badge-high'
    return                 'Critical',    'badge-critical'

def gauge_color(prob):
    if prob < 0.2:  return '#48bb78'
    if prob < 0.5:  return '#f6e05e'
    if prob < 0.7:  return '#ed8936'
    return '#f56565'


# ─────────────────────────────────────────────
# MAIN PANEL
# ─────────────────────────────────────────────
col_result, col_insights = st.columns([1.2, 1], gap="large")

with col_result:
    if predict_btn:
        input_df = build_input()
        prob     = model.predict_proba(input_df)[0][1]
        pct      = prob * 100
        label, badge_cls = risk_label(prob)
        color    = gauge_color(prob)
        panel_cls = 'result-danger' if prob >= 0.5 else 'result-safe'
        verdict   = '⚠️ Likely to Churn' if prob >= 0.5 else '✅ Likely to Stay'

        st.markdown(f"""
        <div class="{panel_cls}">
            <div class="result-title">{verdict}</div>
            <div class="result-prob">{pct:.1f}%</div>
            <div class="result-sub">churn probability</div>
            <span class="badge {badge_cls}">{label}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="gauge-wrap">
            <div class="gauge-bar-bg">
                <div class="gauge-bar-fill"
                     style="width:{pct:.1f}%; background:{color};"></div>
            </div>
            <div class="gauge-labels">
                <span>Low</span><span>Medium</span>
                <span>High</span><span>Critical</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-label">Key Metrics</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Tenure",   f"{tenure} mo")
        m2.metric("Monthly",  f"${monthly_charges:.0f}")
        m3.metric("Lifetime", f"${total_charges:,.0f}")

        # store for insights panel
        st.session_state['predicted'] = True
        st.session_state['prob']      = prob

    else:
        st.markdown("""
        <div style="background:#0f1624; border:1px dashed #1e2d4a;
                    border-radius:16px; padding:3rem 2rem; text-align:center;">
            <div style="font-size:3rem; margin-bottom:1rem;">🔮</div>
            <div style="font-family:'Space Mono',monospace; font-size:0.8rem;
                        color:#4a6080; letter-spacing:0.1em; text-transform:uppercase;">
                Fill in the customer profile<br>and click Predict Churn
            </div>
        </div>
        """, unsafe_allow_html=True)


with col_insights:
    st.markdown('<div class="section-label">Risk Factors</div>', unsafe_allow_html=True)

    if predict_btn:
        def insight(icon, text, val, risk=False):
            color = '#fc8181' if risk else '#68d391'
            return f"""
            <div class="insight-row">
                <span class="insight-icon">{icon}</span>
                <span class="insight-text">{text}</span>
                <span class="insight-val" style="color:{color};">{val}</span>
            </div>"""

        rows = ""

        # Contract
        if contract == 'Month-to-month':
            rows += insight('📄', 'Month-to-month — highest churn risk', '▲ HIGH', risk=True)
        elif contract == 'Two year':
            rows += insight('📄', 'Two-year contract — strong retention', '▼ LOW')
        else:
            rows += insight('📄', 'One-year contract — moderate retention', '~ MED')

        # Internet
        if internet == 'Fiber optic':
            rows += insight('🌐', 'Fiber optic — elevated churn tendency', '▲ HIGH', risk=True)
        elif internet == 'No':
            rows += insight('🌐', 'No internet — lower churn tendency', '▼ LOW')
        else:
            rows += insight('🌐', 'DSL — moderate churn risk', '~ MED')

        # Tenure
        if tenure < 12:
            rows += insight('📅', 'Short tenure — still in critical window', '▲ HIGH', risk=True)
        elif tenure > 36:
            rows += insight('📅', 'Long tenure — loyal customer', '▼ LOW')
        else:
            rows += insight('📅', 'Mid-range tenure — moderate risk', '~ MED')

        # Online Security
        if online_security == 'No':
            rows += insight('🔒', 'No online security — increases churn risk', '▲ RISK', risk=True)
        else:
            rows += insight('🔒', 'Online security active — reduces churn', '▼ GOOD')

        # Tech Support
        if tech_support == 'No':
            rows += insight('🛠️', 'No tech support — dissatisfaction driver', '▲ RISK', risk=True)
        else:
            rows += insight('🛠️', 'Tech support active — improves retention', '▼ GOOD')

        # Payment
        if payment == 'Electronic check':
            rows += insight('💳', 'Electronic check — correlated with churn', '▲ RISK', risk=True)
        else:
            rows += insight('💳', 'Auto-payment — stable billing behaviour', '▼ GOOD')

        st.markdown(f'<div class="metric-card">{rows}</div>', unsafe_allow_html=True)

        # Retention actions
        st.markdown('<div class="section-label">Retention Actions</div>', unsafe_allow_html=True)
        actions = []
        if contract == 'Month-to-month':
            actions.append("🎯 Offer discount to upgrade to annual contract")
        if online_security == 'No':
            actions.append("🔒 Bundle online security at no extra cost")
        if tech_support == 'No':
            actions.append("🛠️ Provide free 3-month tech support trial")
        if tenure < 12:
            actions.append("🎁 Send loyalty reward at the 6-month mark")
        if internet == 'Fiber optic' and monthly_charges > 80:
            actions.append("💰 Offer price lock or plan downgrade option")
        if not actions:
            actions.append("✅ Low risk customer — standard engagement")

        for a in actions:
            st.markdown(f"""
            <div style="background:#0f1624; border:1px solid #1e2d4a;
                        border-radius:8px; padding:0.7rem 1rem;
                        margin-bottom:0.5rem; font-size:0.88rem; color:#a0b0c8;">
                {a}
            </div>
            """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="metric-card" style="text-align:center; padding:2.5rem;">
            <div style="font-size:2rem; margin-bottom:0.5rem;">📊</div>
            <div style="font-family:'Space Mono',monospace; font-size:0.75rem;
                        color:#4a6080; letter-spacing:0.08em; text-transform:uppercase;">
                Risk factors & retention<br>actions appear here
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div style="margin-top:3rem; padding-top:1.5rem; border-top:1px solid #1a2340;
            font-family:'Space Mono',monospace; font-size:0.65rem;
            color:#2a3a52; text-align:center; letter-spacing:0.1em;">
    CUSTOMER CHURN PREDICTION · RANDOM FOREST MODEL · TELCO DATASET
</div>
""", unsafe_allow_html=True)
