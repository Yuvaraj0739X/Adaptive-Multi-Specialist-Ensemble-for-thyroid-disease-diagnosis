"""
Thyroid Disease Diagnosis - Interactive Web Interface
Run: streamlit run app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import CONFIG
from src.models import SpecialistModel
from src.ensemble import AdaptiveEnsemble, calculate_uncertainty

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Thyroid Diagnosis System",
    page_icon="🩺",
    layout="wide",
)

FEATURE_NAMES = [
    'age', 'sex', 'on_thyroxine', 'query_on_thyroxine',
    'on_antithyroid_medication', 'sick', 'pregnant', 'thyroid_surgery',
    'I131_treatment', 'query_hypothyroid', 'query_hyperthyroid', 'lithium',
    'goitre', 'tumor', 'hypopituitary', 'psych',
    'TSH_measured', 'TSH', 'T3_measured', 'T3',
    'TT4_measured', 'TT4', 'T4U_measured', 'T4U',
    'FTI_measured', 'FTI', 'referral_source',
]

REFERRAL_SOURCE_MAP = {
    'SVHC': 0, 'SVI': 1, 'STMW': 2, 'other': 3, 'SVHD': 4,
}

PRESETS = {
    "-- Select preset --": None,
    "Patient A: Healthy Female (age 35)": {
        'age': 35, 'sex': 1, 'on_thyroxine': 0, 'query_on_thyroxine': 0,
        'on_antithyroid_medication': 0, 'sick': 0, 'pregnant': 0,
        'thyroid_surgery': 0, 'I131_treatment': 0, 'query_hypothyroid': 0,
        'query_hyperthyroid': 0, 'lithium': 0, 'goitre': 0, 'tumor': 0,
        'hypopituitary': 0, 'psych': 0,
        'TSH_measured': 1, 'TSH': 1.5, 'T3_measured': 1, 'T3': 2.0,
        'TT4_measured': 1, 'TT4': 120.0, 'T4U_measured': 1, 'T4U': 1.0,
        'FTI_measured': 1, 'FTI': 120.0, 'referral_source': 3,
    },
    "Patient B: Sick Female (age 61, hyperthyroid)": {
        'age': 61, 'sex': 1, 'on_thyroxine': 0, 'query_on_thyroxine': 0,
        'on_antithyroid_medication': 0, 'sick': 0, 'pregnant': 0,
        'thyroid_surgery': 0, 'I131_treatment': 0, 'query_hypothyroid': 0,
        'query_hyperthyroid': 0, 'lithium': 0, 'goitre': 0, 'tumor': 0,
        'hypopituitary': 0, 'psych': 0,
        'TSH_measured': 1, 'TSH': 0.04, 'T3_measured': 1, 'T3': 0.8,
        'TT4_measured': 1, 'TT4': 74.0, 'T4U_measured': 1, 'T4U': 0.75,
        'FTI_measured': 1, 'FTI': 99.0, 'referral_source': 3,
    },
    "Patient C: Borderline Female (age 45)": {
        'age': 45, 'sex': 1, 'on_thyroxine': 0, 'query_on_thyroxine': 1,
        'on_antithyroid_medication': 0, 'sick': 0, 'pregnant': 0,
        'thyroid_surgery': 0, 'I131_treatment': 0, 'query_hypothyroid': 1,
        'query_hyperthyroid': 0, 'lithium': 0, 'goitre': 0, 'tumor': 0,
        'hypopituitary': 0, 'psych': 0,
        'TSH_measured': 1, 'TSH': 6.5, 'T3_measured': 1, 'T3': 1.4,
        'TT4_measured': 1, 'TT4': 75.0, 'T4U_measured': 1, 'T4U': 0.95,
        'FTI_measured': 1, 'FTI': 79.0, 'referral_source': 3,
    },
}


# ── Load models (cached) ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading specialist models...")
def load_ensemble():
    specialists = {}
    for name in ['hormonal', 'clinical', 'generalist']:
        path = os.path.join(CONFIG['MODEL_PATH'], f'{name}_specialist.pkl')
        specialists[name] = SpecialistModel.load_model(path)
    return AdaptiveEnsemble(specialists)


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🩺 Adaptive Multi-Specialist Ensemble")
st.subheader("Thyroid Disease Diagnosis System")
st.markdown("Enter patient data below and click **Diagnose** to get a prediction.")
st.divider()

ensemble = load_ensemble()

# ── Preset selector ───────────────────────────────────────────────────────────
preset_choice = st.selectbox("Load a sample patient:", list(PRESETS.keys()))
preset = PRESETS[preset_choice]

def pv(key, default):
    """Return preset value if preset selected, else default."""
    return preset[key] if preset else default


# ── Input form ────────────────────────────────────────────────────────────────
with st.form("patient_form"):
    st.markdown("### Patient Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        age = st.number_input("Age", min_value=1, max_value=120, value=int(pv('age', 35)))
        sex = st.selectbox("Sex", ["Male", "Female"], index=int(pv('sex', 1)))
        referral_source = st.selectbox(
            "Referral Source",
            list(REFERRAL_SOURCE_MAP.keys()),
            index=int(pv('referral_source', 3)),
        )

    with col2:
        st.markdown("**Clinical Flags**")
        on_thyroxine           = st.checkbox("On thyroxine",               value=bool(pv('on_thyroxine', 0)))
        query_on_thyroxine     = st.checkbox("Query on thyroxine",          value=bool(pv('query_on_thyroxine', 0)))
        on_antithyroid_med     = st.checkbox("On antithyroid medication",   value=bool(pv('on_antithyroid_medication', 0)))
        sick                   = st.checkbox("Sick",                        value=bool(pv('sick', 0)))
        pregnant               = st.checkbox("Pregnant",                    value=bool(pv('pregnant', 0)))
        thyroid_surgery        = st.checkbox("Thyroid surgery",             value=bool(pv('thyroid_surgery', 0)))
        I131_treatment         = st.checkbox("I131 treatment",              value=bool(pv('I131_treatment', 0)))
        query_hypothyroid      = st.checkbox("Query hypothyroid",           value=bool(pv('query_hypothyroid', 0)))
        query_hyperthyroid     = st.checkbox("Query hyperthyroid",          value=bool(pv('query_hyperthyroid', 0)))
        lithium                = st.checkbox("Lithium",                     value=bool(pv('lithium', 0)))
        goitre                 = st.checkbox("Goitre",                      value=bool(pv('goitre', 0)))
        tumor                  = st.checkbox("Tumor",                       value=bool(pv('tumor', 0)))
        hypopituitary          = st.checkbox("Hypopituitary",               value=bool(pv('hypopituitary', 0)))
        psych                  = st.checkbox("Psych",                       value=bool(pv('psych', 0)))

    with col3:
        st.markdown("**Hormone Levels**")
        TSH_measured  = st.checkbox("TSH measured",  value=bool(pv('TSH_measured', 1)))
        TSH           = st.number_input("TSH (uIU/mL)",  min_value=0.0, max_value=500.0, value=float(pv('TSH', 1.5)),  step=0.01, format="%.2f")
        T3_measured   = st.checkbox("T3 measured",   value=bool(pv('T3_measured', 1)))
        T3            = st.number_input("T3 (nmol/L)",    min_value=0.0, max_value=20.0,  value=float(pv('T3', 2.0)),   step=0.1,  format="%.1f")
        TT4_measured  = st.checkbox("TT4 measured",  value=bool(pv('TT4_measured', 1)))
        TT4           = st.number_input("TT4 (nmol/L)",   min_value=0.0, max_value=600.0, value=float(pv('TT4', 120.0)), step=1.0,  format="%.1f")
        T4U_measured  = st.checkbox("T4U measured",  value=bool(pv('T4U_measured', 1)))
        T4U           = st.number_input("T4U (ratio)",    min_value=0.0, max_value=3.0,   value=float(pv('T4U', 1.0)),  step=0.01, format="%.2f")
        FTI_measured  = st.checkbox("FTI measured",  value=bool(pv('FTI_measured', 1)))
        FTI           = st.number_input("FTI (nmol/L)",   min_value=0.0, max_value=600.0, value=float(pv('FTI', 120.0)), step=1.0, format="%.1f")

    submitted = st.form_submit_button("🔍 Diagnose", use_container_width=True, type="primary")

# ── Prediction ────────────────────────────────────────────────────────────────
if submitted:
    patient_data = {
        'age': age,
        'sex': 1 if sex == "Female" else 0,
        'on_thyroxine': int(on_thyroxine),
        'query_on_thyroxine': int(query_on_thyroxine),
        'on_antithyroid_medication': int(on_antithyroid_med),
        'sick': int(sick),
        'pregnant': int(pregnant),
        'thyroid_surgery': int(thyroid_surgery),
        'I131_treatment': int(I131_treatment),
        'query_hypothyroid': int(query_hypothyroid),
        'query_hyperthyroid': int(query_hyperthyroid),
        'lithium': int(lithium),
        'goitre': int(goitre),
        'tumor': int(tumor),
        'hypopituitary': int(hypopituitary),
        'psych': int(psych),
        'TSH_measured': int(TSH_measured),
        'TSH': TSH,
        'T3_measured': int(T3_measured),
        'T3': T3,
        'TT4_measured': int(TT4_measured),
        'TT4': TT4,
        'T4U_measured': int(T4U_measured),
        'T4U': T4U,
        'FTI_measured': int(FTI_measured),
        'FTI': FTI,
        'referral_source': REFERRAL_SOURCE_MAP[referral_source],
    }

    X = pd.DataFrame([patient_data], columns=FEATURE_NAMES)

    # Run ensemble
    ens_proba_arr, details = ensemble.predict_proba(X, return_details=True)
    ens_proba  = ens_proba_arr[0]
    weights    = details['weights'][0]
    prediction = int(np.argmax(ens_proba))
    confidence = float(np.max(ens_proba))
    referral   = confidence < ensemble.confidence_threshold

    st.divider()
    st.markdown("## Diagnosis Result")

    # ── Final verdict ──
    if prediction == 0:
        st.success(f"### NEGATIVE — No Thyroid Disease Detected")
    else:
        st.error(f"### POSITIVE — Thyroid Disease Detected")

    c1, c2, c3 = st.columns(3)
    c1.metric("Diagnosis",   "Negative" if prediction == 0 else "Sick")
    c2.metric("Confidence",  f"{confidence*100:.1f}%")
    c3.metric("Referral Flag", "YES — Review required" if referral else "NO — Accepted")

    if referral:
        st.warning("⚠️ Confidence below 70% — flag for specialist review.")

    # ── Ensemble probabilities ──
    st.divider()
    st.markdown("### Ensemble Output")
    prob_df = pd.DataFrame({
        "Class":       ["Negative (Healthy)", "Sick (Thyroid Disease)"],
        "Probability": [f"{ens_proba[0]*100:.2f}%", f"{ens_proba[1]*100:.2f}%"],
        "Bar":         [ens_proba[0], ens_proba[1]],
    })
    st.bar_chart(prob_df.set_index("Class")["Bar"])

    # ── Specialist breakdown ──
    st.divider()
    st.markdown("### Specialist Breakdown")

    spec_rows = []
    for i, key in enumerate(ensemble.specialist_keys):
        model  = ensemble.specialists[key]
        proba  = model.predict_proba(X)[0]
        unc    = float(calculate_uncertainty(proba))
        spec_rows.append({
            "Specialist":    model.name,
            "P(Negative)":   f"{proba[0]*100:.2f}%",
            "P(Sick)":       f"{proba[1]*100:.2f}%",
            "Confidence":    f"{(1-unc)*100:.2f}%",
            "Uncertainty":   f"{unc*100:.2f}%",
            "Adaptive Weight": f"{weights[i]*100:.2f}%",
        })

    st.dataframe(pd.DataFrame(spec_rows), use_container_width=True, hide_index=True)

    # ── Weight chart ──
    weight_df = pd.DataFrame({
        "Specialist": [r["Specialist"] for r in spec_rows],
        "Weight":     [weights[i] for i in range(len(spec_rows))],
    }).set_index("Specialist")
    st.bar_chart(weight_df)

    # ── Raw data preview ──
    with st.expander("View raw input vector"):
        st.dataframe(X, use_container_width=True)
