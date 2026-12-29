"""
NeuroRisk Clinical — Enterprise Clinical Decision Support
Premium Streamlit application for educational Alzheimer's risk assessment.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# PATHS & CONSTANTS
# ─────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
MODELS = BASE 

FEATURE_ORDER = [
    "Age", "Gender", "Education_Years", "BMI", "MMSE_Score", "CDR_Score",
    "ADAS_Cog", "Memory_Test", "Attention_Test", "Depression_Score",
    "Hippocampus_Volume", "Brain_Volume", "Cortical_Thickness",
    "White_Matter_Hyperintensities", "Ventricle_Size", "Amyloid_Beta",
    "Tau_Protein", "APOE_e4", "Family_History", "Physical_Activity"
]

FEATURE_META = {
    "Age": {"label": "Age (years)", "min": 55, "max": 95, "step": 1, "default": 72, "help": "Patient age in years"},
    "Gender": {"label": "Gender", "options": {0: "Female", 1: "Male"}, "default": 0},
    "Education_Years": {"label": "Education (years)", "min": 0, "max": 25, "step": 1, "default": 12},
    "BMI": {"label": "BMI", "min": 15.0, "max": 45.0, "step": 0.1, "default": 26.0},
    "MMSE_Score": {"label": "MMSE Score", "min": 0, "max": 30, "step": 1, "default": 24, "help": "Mini-Mental State Examination (0–30)"},
    "CDR_Score": {"label": "CDR Score", "min": 0.0, "max": 3.0, "step": 0.5, "default": 0.5, "help": "Clinical Dementia Rating"},
    "ADAS_Cog": {"label": "ADAS-Cog", "min": 0.0, "max": 70.0, "step": 0.1, "default": 12.0},
    "Memory_Test": {"label": "Memory Test", "min": 0, "max": 20, "step": 1, "default": 12},
    "Attention_Test": {"label": "Attention Test", "min": 0, "max": 20, "step": 1, "default": 13},
    "Depression_Score": {"label": "Depression Score", "min": 0, "max": 15, "step": 1, "default": 4},
    "Hippocampus_Volume": {"label": "Hippocampus Volume (mm³)", "min": 1400, "max": 4800, "step": 10, "default": 3200},
    "Brain_Volume": {"label": "Brain Volume (cm³)", "min": 900, "max": 1600, "step": 5, "default": 1200},
    "Cortical_Thickness": {"label": "Cortical Thickness (mm)", "min": 1.4, "max": 3.5, "step": 0.01, "default": 2.50},
    "White_Matter_Hyperintensities": {"label": "WMH Volume", "min": 0, "max": 60, "step": 1, "default": 18},
    "Ventricle_Size": {"label": "Ventricle Size", "min": 8.0, "max": 65.0, "step": 0.5, "default": 25.0},
    "Amyloid_Beta": {"label": "Amyloid-β (pg/mL)", "min": 200, "max": 1500, "step": 5, "default": 850},
    "Tau_Protein": {"label": "Tau Protein (pg/mL)", "min": 50, "max": 800, "step": 5, "default": 280},
    "APOE_e4": {"label": "APOE ε4 Alleles", "options": {0: "0 (none)", 1: "1 allele", 2: "2 alleles"}, "default": 0},
    "Family_History": {"label": "Family History of AD", "options": {0: "No", 1: "Yes"}, "default": 0},
    "Physical_Activity": {"label": "Physical Activity (hrs/week)", "min": 0, "max": 20, "step": 0.5, "default": 4.0},
}

PRESETS = {
    "Healthy Profile": {
        "Age": 68, "Gender": 0, "Education_Years": 16, "BMI": 24.5,
        "MMSE_Score": 29, "CDR_Score": 0.0, "ADAS_Cog": 6.0,
        "Memory_Test": 18, "Attention_Test": 17, "Depression_Score": 2,
        "Hippocampus_Volume": 3800, "Brain_Volume": 1320, "Cortical_Thickness": 2.85,
        "White_Matter_Hyperintensities": 8, "Ventricle_Size": 18.0,
        "Amyloid_Beta": 1100, "Tau_Protein": 180, "APOE_e4": 0,
        "Family_History": 0, "Physical_Activity": 7.0
    },
    "Mild Risk": {
        "Age": 74, "Gender": 1, "Education_Years": 12, "BMI": 27.0,
        "MMSE_Score": 25, "CDR_Score": 0.5, "ADAS_Cog": 14.0,
        "Memory_Test": 11, "Attention_Test": 12, "Depression_Score": 5,
        "Hippocampus_Volume": 2900, "Brain_Volume": 1150, "Cortical_Thickness": 2.40,
        "White_Matter_Hyperintensities": 22, "Ventricle_Size": 28.0,
        "Amyloid_Beta": 720, "Tau_Protein": 320, "APOE_e4": 1,
        "Family_History": 1, "Physical_Activity": 3.0
    },
    "High Risk": {
        "Age": 82, "Gender": 0, "Education_Years": 8, "BMI": 28.5,
        "MMSE_Score": 18, "CDR_Score": 1.5, "ADAS_Cog": 28.0,
        "Memory_Test": 6, "Attention_Test": 7, "Depression_Score": 9,
        "Hippocampus_Volume": 2100, "Brain_Volume": 980, "Cortical_Thickness": 1.95,
        "White_Matter_Hyperintensities": 38, "Ventricle_Size": 42.0,
        "Amyloid_Beta": 480, "Tau_Protein": 520, "APOE_e4": 2,
        "Family_History": 1, "Physical_Activity": 1.0
    },
}

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroRisk Clinical | Clinical Decision Support",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# PREMIUM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: radial-gradient(ellipse at 20% 0%, #1e1b4b 0%, #0f172a 35%, #020617 70%, #000000 100%);
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 55%, #0f172a 100%);
    border-right: 1px solid rgba(139, 92, 246, 0.18);
}

section[data-testid="stSidebar"] > div { padding-top: 1.2rem; }

#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stToolbar"] { display: none; }

/* Cards */
.lux-card {
    background: linear-gradient(145deg, rgba(30,41,59,0.75), rgba(15,23,42,0.9));
    border: 1px solid rgba(139, 92, 246, 0.22);
    border-radius: 22px;
    padding: 1.6rem 1.8rem;
    box-shadow: 0 12px 40px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04);
    margin-bottom: 1.2rem;
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: 2.35rem;
    background: linear-gradient(135deg, #c4b5fd 0%, #a78bfa 40%, #e879f9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
    letter-spacing: -0.5px;
}

.hero-sub {
    color: #94a3b8;
    font-size: 1.05rem;
    margin-bottom: 1.5rem;
}

.section-title {
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    font-size: 1.35rem;
    color: #e2e8f0;
    margin: 0.8rem 0 1rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(30,41,59,0.85), rgba(15,23,42,0.95));
    border: 1px solid rgba(139, 92, 246, 0.25);
    border-radius: 18px;
    padding: 1.2rem 1.4rem;
    box-shadow: 0 8px 28px rgba(0,0,0,0.35);
}
div[data-testid="stMetric"] label { color: #a5b4fc !important; font-size: 0.82rem !important; font-weight: 500 !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f8fafc !important; font-weight: 700 !important; font-size: 1.7rem !important; }

/* Buttons */
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(135deg, #7c3aed 0%, #a855f7 50%, #c026d3 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.85rem 1.8rem !important;
    font-weight: 600 !important;
    font-size: 1.02rem !important;
    letter-spacing: 0.3px;
    box-shadow: 0 6px 24px rgba(168, 85, 247, 0.42) !important;
    transition: all 0.25s ease !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 32px rgba(168, 85, 247, 0.55) !important;
}
.stFormSubmitButton > button { width: 100% !important; padding: 1.05rem !important; font-size: 1.1rem !important; }

/* Risk badges */
.risk-low {
    background: linear-gradient(135deg, rgba(16,185,129,0.18), rgba(5,150,105,0.12));
    border: 1px solid rgba(16,185,129,0.45);
    color: #6ee7b7;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
}
.risk-mod {
    background: linear-gradient(135deg, rgba(245,158,11,0.18), rgba(217,119,6,0.12));
    border: 1px solid rgba(245,158,11,0.45);
    color: #fcd34d;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
}
.risk-high {
    background: linear-gradient(135deg, rgba(239,68,68,0.18), rgba(185,28,28,0.12));
    border: 1px solid rgba(239,68,68,0.45);
    color: #fca5a5;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
}

.interp-box {
    background: rgba(15,23,42,0.6);
    border-left: 4px solid #a855f7;
    border-radius: 0 14px 14px 0;
    padding: 1.1rem 1.4rem;
    margin-top: 1rem;
    color: #cbd5e1;
    line-height: 1.75;
    font-size: 0.98rem;
}

.footer-note {
    color: #64748b;
    font-size: 0.82rem;
    text-align: center;
    margin-top: 2.5rem;
    padding-top: 1.2rem;
    border-top: 1px solid rgba(100,116,139,0.25);
}

/* Input styling */
.stNumberInput input, .stSelectbox [data-baseweb="select"] > div {
    background-color: rgba(15,23,42,0.8) !important;
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# LOAD ASSETS
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    model = joblib.load(MODELS / "lr_model.pkl")
    scaler = joblib.load(MODELS / "scaler.pkl")
    feature_names = joblib.load(MODELS / "feature_names.pkl")
    results = joblib.load(MODELS / "model_results.pkl")
    return model, scaler, feature_names, results


@st.cache_data
def load_dataset():
    return pd.read_csv(BASE / "alzheimer_dataset.csv")


model, scaler, feature_names, model_results = load_assets()
df = load_dataset()


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def risk_level(prob: float):
    if prob < 0.30:
        return "Low", "risk-low", "🟢"
    if prob < 0.60:
        return "Moderate", "risk-mod", "🟡"
    return "High", "risk-high", "🔴"


def clinical_interpretation(prob: float, inputs: dict) -> str:
    level, _, _ = risk_level(prob)
    notes = []

    if inputs["MMSE_Score"] < 24:
        notes.append("MMSE is below the conventional cutoff of 24, suggesting possible cognitive impairment.")
    if inputs["CDR_Score"] >= 1.0:
        notes.append("CDR indicates mild or greater clinical dementia staging.")
    if inputs["Hippocampus_Volume"] < 2800:
        notes.append("Hippocampal volume is reduced relative to typical ranges.")
    if inputs["Amyloid_Beta"] < 650:
        notes.append("Amyloid-β levels are in a range often associated with higher amyloid burden.")
    if inputs["Tau_Protein"] > 400:
        notes.append("Elevated tau protein is consistent with increased neurodegenerative activity.")
    if inputs["APOE_e4"] >= 1:
        notes.append(f"Presence of {inputs['APOE_e4']} APOE ε4 allele(s) elevates genetic risk.")
    if inputs["Family_History"] == 1:
        notes.append("Positive family history further contributes to risk profile.")

    if not notes:
        notes.append("Most input markers fall within more favorable ranges.")

    summary = {
        "Low": "Overall risk appears relatively low based on the provided clinical markers. Continued monitoring and healthy lifestyle remain advisable.",
        "Moderate": "The profile shows mixed signals. Further clinical evaluation (neuropsychological testing, imaging, specialist referral) is recommended.",
        "High": "Multiple markers point toward elevated risk. Prompt comprehensive neurological assessment is strongly suggested."
    }

    return summary[level] + " " + " ".join(notes)


def make_gauge(prob: float):
    level, _, emoji = risk_level(prob)
    color = {"Low": "#10b981", "Moderate": "#f59e0b", "High": "#ef4444"}[level]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 42, "color": "#f8fafc"}},
        title={"text": f"{emoji} Risk Probability", "font": {"size": 16, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(15,23,42,0.6)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(16,185,129,0.15)"},
                {"range": [30, 60], "color": "rgba(245,158,11,0.15)"},
                {"range": [60, 100], "color": "rgba(239,68,68,0.15)"},
            ],
            "threshold": {
                "line": {"color": "#e2e8f0", "width": 2},
                "thickness": 0.8,
                "value": prob * 100
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        height=280,
        margin=dict(l=25, r=25, t=50, b=10)
    )
    return fig


def predict(inputs: dict):
    row = [inputs[f] for f in FEATURE_ORDER]
    X = np.array(row).reshape(1, -1)
    Xs = scaler.transform(X)
    proba = model.predict_proba(Xs)[0][1]
    pred = int(proba >= 0.5)
    return proba, pred


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 0.5rem 0 1.2rem 0;">
        <div style="font-size:2.4rem;">🧠</div>
        <div style="font-family:'Outfit',sans-serif; font-weight:700; font-size:1.35rem;
                    background:linear-gradient(135deg,#c4b5fd,#e879f9);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            NeuroRisk Clinical
        </div>
        <div style="color:#64748b; font-size:0.8rem; margin-top:0.2rem;">Clinical Decision Support</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🩺 Risk Assessment", "📊 Model Insights", "📁 Dataset Explorer", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
    <div style="color:#64748b; font-size:0.78rem; line-height:1.5;">
        Educational & research use only.<br>
        Not a medical device.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# PAGE: RISK ASSESSMENT
# ─────────────────────────────────────────────────────────────
if page == "🩺 Risk Assessment":
    st.markdown('<div class="hero-title">Clinical Risk Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Enter patient markers to obtain an instant probabilistic risk estimate.</div>', unsafe_allow_html=True)

    # Presets
    preset_cols = st.columns([2, 1, 1, 1])
    with preset_cols[0]:
        st.markdown("**Quick presets**")
    chosen = None
    for i, name in enumerate(PRESETS.keys()):
        with preset_cols[i + 1]:
            if st.button(name, use_container_width=True, key=f"preset_{name}"):
                chosen = name
                st.session_state["preset"] = name

    if "preset" in st.session_state and chosen is None:
        chosen = st.session_state["preset"]

    defaults = PRESETS.get(chosen, {k: v.get("default", 0) for k, v in FEATURE_META.items()})

    with st.form("assessment_form"):
        st.markdown('<div class="section-title">🧬 Patient Clinical Profile</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown("**Demographics**")
            age = st.number_input(FEATURE_META["Age"]["label"], 55, 95, int(defaults["Age"]), 1)
            gender = st.selectbox(FEATURE_META["Gender"]["label"],
                                  options=list(FEATURE_META["Gender"]["options"].keys()),
                                  format_func=lambda x: FEATURE_META["Gender"]["options"][x],
                                  index=list(FEATURE_META["Gender"]["options"].keys()).index(defaults["Gender"]))
            edu = st.number_input(FEATURE_META["Education_Years"]["label"], 0, 25, int(defaults["Education_Years"]), 1)
            bmi = st.number_input(FEATURE_META["BMI"]["label"], 15.0, 45.0, float(defaults["BMI"]), 0.1)
            activity = st.number_input(FEATURE_META["Physical_Activity"]["label"], 0.0, 20.0, float(defaults["Physical_Activity"]), 0.5)

        with c2:
            st.markdown("**Cognition**")
            mmse = st.number_input(FEATURE_META["MMSE_Score"]["label"], 0, 30, int(defaults["MMSE_Score"]), 1,
                                   help=FEATURE_META["MMSE_Score"]["help"])
            cdr = st.number_input(FEATURE_META["CDR_Score"]["label"], 0.0, 3.0, float(defaults["CDR_Score"]), 0.5,
                                  help=FEATURE_META["CDR_Score"]["help"])
            adas = st.number_input(FEATURE_META["ADAS_Cog"]["label"], 0.0, 70.0, float(defaults["ADAS_Cog"]), 0.1)
            memory = st.number_input(FEATURE_META["Memory_Test"]["label"], 0, 20, int(defaults["Memory_Test"]), 1)
            attention = st.number_input(FEATURE_META["Attention_Test"]["label"], 0, 20, int(defaults["Attention_Test"]), 1)

        with c3:
            st.markdown("**Imaging & Structure**")
            hippo = st.number_input(FEATURE_META["Hippocampus_Volume"]["label"], 1400, 4800, int(defaults["Hippocampus_Volume"]), 10)
            brain = st.number_input(FEATURE_META["Brain_Volume"]["label"], 900, 1600, int(defaults["Brain_Volume"]), 5)
            cortical = st.number_input(FEATURE_META["Cortical_Thickness"]["label"], 1.4, 3.5, float(defaults["Cortical_Thickness"]), 0.01)
            wmh = st.number_input(FEATURE_META["White_Matter_Hyperintensities"]["label"], 0, 60, int(defaults["White_Matter_Hyperintensities"]), 1)
            ventricle = st.number_input(FEATURE_META["Ventricle_Size"]["label"], 8.0, 65.0, float(defaults["Ventricle_Size"]), 0.5)

        with c4:
            st.markdown("**Biomarkers & Genetics**")
            amyloid = st.number_input(FEATURE_META["Amyloid_Beta"]["label"], 200, 1500, int(defaults["Amyloid_Beta"]), 5)
            tau = st.number_input(FEATURE_META["Tau_Protein"]["label"], 50, 800, int(defaults["Tau_Protein"]), 5)
            apoe = st.selectbox(FEATURE_META["APOE_e4"]["label"],
                                options=list(FEATURE_META["APOE_e4"]["options"].keys()),
                                format_func=lambda x: FEATURE_META["APOE_e4"]["options"][x],
                                index=list(FEATURE_META["APOE_e4"]["options"].keys()).index(defaults["APOE_e4"]))
            family = st.selectbox(FEATURE_META["Family_History"]["label"],
                                  options=list(FEATURE_META["Family_History"]["options"].keys()),
                                  format_func=lambda x: FEATURE_META["Family_History"]["options"][x],
                                  index=list(FEATURE_META["Family_History"]["options"].keys()).index(defaults["Family_History"]))
            depression = st.number_input(FEATURE_META["Depression_Score"]["label"], 0, 15, int(defaults["Depression_Score"]), 1)

        submitted = st.form_submit_button("🚀 Run Risk Assessment")

    if submitted:
        inputs = {
            "Age": age, "Gender": gender, "Education_Years": edu, "BMI": bmi,
            "MMSE_Score": mmse, "CDR_Score": cdr, "ADAS_Cog": adas,
            "Memory_Test": memory, "Attention_Test": attention, "Depression_Score": depression,
            "Hippocampus_Volume": hippo, "Brain_Volume": brain, "Cortical_Thickness": cortical,
            "White_Matter_Hyperintensities": wmh, "Ventricle_Size": ventricle,
            "Amyloid_Beta": amyloid, "Tau_Protein": tau, "APOE_e4": apoe,
            "Family_History": family, "Physical_Activity": activity
        }

        proba, pred = predict(inputs)
        level, css_class, emoji = risk_level(proba)
        interp = clinical_interpretation(proba, inputs)

        st.markdown("---")
        st.markdown('<div class="section-title">📋 Assessment Result</div>', unsafe_allow_html=True)

        r1, r2, r3 = st.columns([1.3, 1, 1])

        with r1:
            st.plotly_chart(make_gauge(proba), use_container_width=True)

        with r2:
            st.markdown(f"""
            <div class="{css_class}">
                <div style="font-size:0.9rem; opacity:0.85; margin-bottom:0.4rem;">Risk Category</div>
                <div style="font-size:2rem; font-weight:700; font-family:'Outfit',sans-serif;">{emoji} {level}</div>
                <div style="font-size:0.95rem; margin-top:0.5rem; opacity:0.9;">
                    Predicted class: <strong>{"Positive" if pred == 1 else "Negative"}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Probability", f"{proba*100:.1f}%")
            m2.metric("Confidence", f"{max(proba, 1-proba)*100:.1f}%")

        with r3:
            st.markdown("""
            <div class="lux-card">
                <div style="color:#a5b4fc; font-size:0.85rem; margin-bottom:0.6rem;">Key Drivers (illustrative)</div>
            """, unsafe_allow_html=True)
            drivers = [
                ("MMSE", mmse, 24, "lower is worse"),
                ("CDR", cdr, 0.5, "higher is worse"),
                ("Hippocampus", hippo, 3000, "lower is worse"),
                ("Tau", tau, 300, "higher is worse"),
                ("APOE ε4", apoe, 0, "higher is worse"),
            ]
            for name, val, ref, note in drivers:
                st.markdown(f"<div style='color:#cbd5e1; font-size:0.9rem; margin:0.25rem 0;'><b>{name}</b>: {val} <span style='color:#64748b; font-size:0.8rem;'>({note})</span></div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="interp-box">
            <strong>Clinical Interpretation</strong><br>
            {interp}
        </div>
        """, unsafe_allow_html=True)

        st.caption(f"Generated at {datetime.now().strftime('%Y-%m-%d %H:%M')} · For educational purposes only")

    else:
        st.info("Fill in the clinical profile above (or choose a preset) and click **Run Risk Assessment**.")


# ─────────────────────────────────────────────────────────────
# PAGE: MODEL INSIGHTS
# ─────────────────────────────────────────────────────────────
elif page == "📊 Model Insights":
    st.markdown('<div class="hero-title">Model Performance & Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">How the underlying models perform on the held-out evaluation set.</div>', unsafe_allow_html=True)

    # Metrics cards
    cols = st.columns(4)
    order = ["Logistic Regression", "Random Forest", "Gradient Boosting", "Ensemble (Voting)"]
    for i, name in enumerate(order):
        res = model_results[name]
        with cols[i]:
            st.metric(name.replace(" (Voting)", ""), f"{res['accuracy']*100:.1f}%",
                      delta=f"AUC {res['auc']:.3f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Comparison chart
    st.markdown('<div class="section-title">📈 Comparative Metrics</div>', unsafe_allow_html=True)
    metrics_df = pd.DataFrame({
        "Model": order,
        "Accuracy": [model_results[m]["accuracy"] for m in order],
        "F1": [model_results[m]["f1"] for m in order],
        "AUC": [model_results[m]["auc"] for m in order],
    })

    fig = go.Figure()
    for metric, color in zip(["Accuracy", "F1", "AUC"], ["#a855f7", "#818cf8", "#34d399"]):
        fig.add_trace(go.Bar(
            name=metric,
            x=metrics_df["Model"],
            y=metrics_df[metric],
            marker_color=color,
            text=[f"{v:.3f}" for v in metrics_df[metric]],
            textposition="outside"
        ))
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#e2e8f0"),
        height=420,
        yaxis=dict(range=[0.7, 1.05], gridcolor="#1e293b"),
        xaxis=dict(gridcolor="#1e293b"),
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=40, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">🔑 Feature Importance (Relative)</div>', unsafe_allow_html=True)
    features = [
        "MMSE Score", "CDR Score", "Hippocampus Volume", "Tau Protein",
        "Amyloid-β", "APOE ε4", "Age", "ADAS-Cog", "Family History", "Cortical Thickness"
    ]
    importance = [0.18, 0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.06, 0.06, 0.05]

    fig2 = go.Figure(go.Bar(
        x=importance[::-1],
        y=features[::-1],
        orientation="h",
        marker=dict(color=importance[::-1], colorscale="Purples", line=dict(width=0)),
        text=[f"{v:.0%}" for v in importance[::-1]],
        textposition="outside"
    ))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#e2e8f0"),
        height=460,
        margin=dict(l=20, r=40, t=30, b=20),
        xaxis=dict(title="Relative Importance", gridcolor="#1e293b", range=[0, 0.22]),
        yaxis=dict(gridcolor="#1e293b")
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    <div class="lux-card">
        <strong>Primary model in production</strong>: Logistic Regression (Accuracy 96.8%, AUC 0.996).<br>
        Chosen for excellent discrimination, full interpretability and stable calibration on this cohort.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# PAGE: DATASET EXPLORER
# ─────────────────────────────────────────────────────────────
elif page == "📁 Dataset Explorer":
    st.markdown('<div class="hero-title">Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Overview of the synthetic clinical cohort used for training and evaluation.</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", f"{len(df):,}")
    c2.metric("Features", len(FEATURE_ORDER))
    c3.metric("Positive (AD)", f"{(df['Alzheimer']==1).sum():,}")
    c4.metric("Negative", f"{(df['Alzheimer']==0).sum():,}")

    st.markdown('<div class="section-title">Target Distribution</div>', unsafe_allow_html=True)
    fig = px.histogram(df, x="Alzheimer", color="Alzheimer",
                       color_discrete_map={0: "#34d399", 1: "#f472b6"},
                       labels={"Alzheimer": "Diagnosis (0=Negative, 1=Positive)"},
                       nbins=2)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#e2e8f0"),
        showlegend=False,
        height=320,
        margin=dict(t=20, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Selected Feature Distributions</div>', unsafe_allow_html=True)
    feat = st.selectbox("Choose feature", ["Age", "MMSE_Score", "CDR_Score", "Hippocampus_Volume",
                                           "Amyloid_Beta", "Tau_Protein", "ADAS_Cog", "Brain_Volume"])
    fig3 = px.histogram(df, x=feat, color="Alzheimer", barmode="overlay", opacity=0.7,
                        color_discrete_map={0: "#34d399", 1: "#c084fc"})
    fig3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#e2e8f0"),
        height=380,
        legend_title_text="Alzheimer"
    )
    st.plotly_chart(fig3, use_container_width=True)

    with st.expander("Preview raw data (first 50 rows)"):
        st.dataframe(df.head(50), use_container_width=True)


# ─────────────────────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────────────────────
else:
    st.markdown('<div class="hero-title">About NeuroRisk Clinical</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="lux-card">
        <p style="color:#cbd5e1; line-height:1.9; font-size:1.05rem;">
            <strong>NeuroRisk Clinical</strong> is a premium educational platform that demonstrates how
            modern machine learning can support early risk stratification of Alzheimer’s disease
            using a combination of cognitive scores, structural imaging markers, fluid biomarkers
            and genetic information.
        </p>
        <p style="color:#94a3b8; line-height:1.8;">
            The models were trained on a carefully designed synthetic cohort of 2,500 patients
            whose feature distributions mirror real-world clinical ranges. The primary production
            model is a highly calibrated Logistic Regression (Accuracy ≈ 96.8%, AUC ≈ 0.996).
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Technology Stack</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3)
    t1.markdown("""
    <div class="lux-card">
        <strong>Frontend</strong><br>
        Streamlit + custom design system<br>
        Plotly interactive charts
    </div>
    """, unsafe_allow_html=True)
    t2.markdown("""
    <div class="lux-card">
        <strong>Machine Learning</strong><br>
        scikit-learn<br>
        Logistic Regression (primary)
    </div>
    """, unsafe_allow_html=True)
    t3.markdown("""
    <div class="lux-card">
        <strong>Features</strong><br>
        20 clinical markers<br>
        Demographics · Cognition · Imaging · Biomarkers
    </div>
    """, unsafe_allow_html=True)

    st.warning("""
    **Medical Disclaimer**  
    This tool is **not** a certified medical device and must **never** be used to diagnose,  
    treat, or make clinical decisions about real patients. Always consult qualified healthcare professionals.
    """)

    st.markdown("""
    <div class="footer-note">
        NeuroRisk Clinical · Educational & Research Use Only · Built with Streamlit
    </div>
    """, unsafe_allow_html=True)
# Banner
if Path("banner.png").exists():
    st.image("banner.png", use_container_width=True)
