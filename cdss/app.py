import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt


# 1. Page Configuration
st.set_page_config(
    page_title="ICU Mortality Prediction CDSS",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Sidebar: Metadata & Clinical Settings
with st.sidebar:
    st.title("System Metadata")
    st.markdown("### CDSS Engine v2.1 (IEEE 2026)")
    st.markdown("**Algorithm:** Soft-Voting Ensemble (XGBoost + MLP)")
    st.markdown("**Cohort:** 50,920 adult ICU admissions (MIMIC-IV v2.2)")
    st.markdown("**Validation:** 5-Fold Stratified Cross-Validation")

    st.markdown("---")
    st.markdown("### Internal Performance (MIMIC test)")
    st.markdown("- **AUROC:** 0.888 (95% CI: 0.883–0.891)")
    st.markdown("- **Brier Score:** 0.074")
    st.markdown("- **ECE:** 0.090 (raw) → 0.006 (Platt-calibrated)")

    st.markdown("---")
    st.markdown("### External Validation (eICU-CRD)")
    st.markdown("- **n = 138,868** patients, 200+ hospitals")
    st.markdown("- **AUROC:** 0.856")
    st.markdown("- **ECE:** 0.167 (raw) → 0.045 (Platt-calibrated)")

    st.markdown("---")
    st.markdown("### Clinical Settings")
    st.markdown("Adjust the sensitivity based on ICU capacity:")

    decision_threshold = st.slider(
        "Mortality Alert Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Lower threshold = Higher Recall (catches more at-risk patients but increases false alarms)."
    )
    st.caption(f"Current Setting: Alarm triggers if Risk >= {decision_threshold * 100:.0f}%")

    st.markdown("---")
    st.markdown("### Verifiability Indicators")
    show_verification = st.checkbox("Show verification panel", value=True)
    show_taxonomy_legend = st.checkbox("Show A/B/C feature legend", value=False)

    st.markdown("---")
    st.info("Developed by: Chen Yuqi")

# 3. Feature Configuration
FEATURE_ORDER = [
    'Age', 'DiasBP_mean', 'HeartRate_mean', 'MeanBP_mean', 'RespRate_mean',
    'SpO2_mean', 'SysBP_mean', 'Temperature_mean', 'DiasBP_min', 'HeartRate_min',
    'MeanBP_min', 'RespRate_min', 'SpO2_min', 'SysBP_min', 'Temperature_min',
    'DiasBP_max', 'HeartRate_max', 'MeanBP_max', 'RespRate_max', 'SpO2_max',
    'SysBP_max', 'Temperature_max',
    'BUN_mean', 'Bilirubin_Total_mean', 'Chloride_mean', 'Creatinine_mean',
    'Glucose_mean', 'Hematocrit_mean', 'Hemoglobin_mean', 'Lactate_mean',
    'Platelet_Count_mean', 'Potassium_mean', 'Sodium_mean', 'WBC_mean',
    'BUN_min', 'Bilirubin_Total_min', 'Chloride_min', 'Creatinine_min',
    'Glucose_min', 'Hematocrit_min', 'Hemoglobin_min', 'Lactate_min',
    'Platelet_Count_min', 'Potassium_min', 'Sodium_min', 'WBC_min',
    'BUN_max', 'Bilirubin_Total_max', 'Chloride_max', 'Creatinine_max',
    'Glucose_max', 'Hematocrit_max', 'Hemoglobin_max', 'Lactate_max',
    'Platelet_Count_max', 'Potassium_max', 'Sodium_max', 'WBC_max',
]

CLINICAL_NAMES = {
    'Age': 'Age (Years)',
    'DiasBP_mean': 'Mean Diastolic BP (mmHg)', 'HeartRate_mean': 'Mean Heart Rate (bpm)',
    'MeanBP_mean': 'Mean Arterial Pressure (mmHg)', 'RespRate_mean': 'Mean Resp Rate (bpm)',
    'SpO2_mean': 'Mean SpO2 (%)', 'SysBP_mean': 'Mean Systolic BP (mmHg)',
    'Temperature_mean': 'Mean Temperature (C)',
    'DiasBP_min': 'Min Diastolic BP', 'HeartRate_min': 'Min Heart Rate',
    'MeanBP_min': 'Min Arterial Pressure', 'RespRate_min': 'Min Resp Rate',
    'SpO2_min': 'Min SpO2 (%)', 'SysBP_min': 'Min Systolic BP (mmHg)',
    'Temperature_min': 'Min Temperature (C)',
    'DiasBP_max': 'Max Diastolic BP', 'HeartRate_max': 'Max Heart Rate',
    'MeanBP_max': 'Max Arterial Pressure', 'RespRate_max': 'Max Resp Rate',
    'SpO2_max': 'Max SpO2', 'SysBP_max': 'Max Systolic BP',
    'Temperature_max': 'Max Temperature (C)',
    'BUN_mean': 'Mean BUN (mg/dL)', 'Bilirubin_Total_mean': 'Mean Bilirubin (mg/dL)',
    'Chloride_mean': 'Mean Chloride (mEq/L)', 'Creatinine_mean': 'Mean Creatinine (mg/dL)',
    'Glucose_mean': 'Mean Glucose (mg/dL)', 'Hematocrit_mean': 'Mean Hematocrit (%)',
    'Hemoglobin_mean': 'Mean Hemoglobin (g/dL)', 'Lactate_mean': 'Mean Lactate (mmol/L)',
    'Platelet_Count_mean': 'Mean Platelets (K/uL)', 'Potassium_mean': 'Mean Potassium (mEq/L)',
    'Sodium_mean': 'Mean Sodium (mEq/L)', 'WBC_mean': 'Mean WBC (K/uL)',
    'BUN_min': 'Min BUN', 'Bilirubin_Total_min': 'Min Bilirubin',
    'Chloride_min': 'Min Chloride', 'Creatinine_min': 'Min Creatinine',
    'Glucose_min': 'Min Glucose', 'Hematocrit_min': 'Min Hematocrit',
    'Hemoglobin_min': 'Min Hemoglobin', 'Lactate_min': 'Min Lactate',
    'Platelet_Count_min': 'Min Platelets', 'Potassium_min': 'Min Potassium',
    'Sodium_min': 'Min Sodium', 'WBC_min': 'Min WBC',
    'BUN_max': 'Max BUN', 'Bilirubin_Total_max': 'Max Bilirubin',
    'Chloride_max': 'Max Chloride', 'Creatinine_max': 'Max Creatinine',
    'Glucose_max': 'Max Glucose', 'Hematocrit_max': 'Max Hematocrit',
    'Hemoglobin_max': 'Max Hemoglobin', 'Lactate_max': 'Max Lactate',
    'Platelet_Count_max': 'Max Platelets', 'Potassium_max': 'Max Potassium',
    'Sodium_max': 'Max Sodium', 'WBC_max': 'Max WBC',
}

# Population medians (from training set) as defaults
DEFAULTS = {
    'Age': 65.0, 'DiasBP_mean': 64.18, 'HeartRate_mean': 82.69,
    'MeanBP_mean': 77.0, 'RespRate_mean': 18.31, 'SpO2_mean': 97.07,
    'SysBP_mean': 116.58, 'Temperature_mean': 36.81,
    'DiasBP_min': 49.0, 'HeartRate_min': 68.0, 'MeanBP_min': 62.0,
    'RespRate_min': 12.0, 'SpO2_min': 93.0, 'SysBP_min': 96.0,
    'Temperature_min': 36.44,
    'DiasBP_max': 85.0, 'HeartRate_max': 100.0, 'MeanBP_max': 97.0,
    'RespRate_max': 26.0, 'SpO2_max': 100.0, 'SysBP_max': 140.0,
    'Temperature_max': 37.17,
    'BUN_mean': 17.33, 'Bilirubin_Total_mean': 0.7, 'Chloride_mean': 105.0,
    'Creatinine_mean': 0.9, 'Glucose_mean': 124.0, 'Hematocrit_mean': 32.43,
    'Hemoglobin_mean': 10.8, 'Lactate_mean': 1.8, 'Platelet_Count_mean': 188.0,
    'Potassium_mean': 4.1, 'Sodium_mean': 139.0, 'WBC_mean': 10.7,
    'BUN_min': 16.0, 'Bilirubin_Total_min': 0.7, 'Chloride_min': 104.0,
    'Creatinine_min': 0.9, 'Glucose_min': 114.0, 'Hematocrit_min': 31.2,
    'Hemoglobin_min': 10.4, 'Lactate_min': 1.5, 'Platelet_Count_min': 179.0,
    'Potassium_min': 3.9, 'Sodium_min': 138.0, 'WBC_min': 9.7,
    'BUN_max': 18.0, 'Bilirubin_Total_max': 0.7, 'Chloride_max': 106.0,
    'Creatinine_max': 0.9, 'Glucose_max': 131.0, 'Hematocrit_max': 33.9,
    'Hemoglobin_max': 11.2, 'Lactate_max': 2.1, 'Platelet_Count_max': 198.0,
    'Potassium_max': 4.3, 'Sodium_max': 140.0, 'WBC_max': 11.6,
}

# Valid physiological ranges for input validation
VALID_RANGES = {
    'Age': (18, 120), 'DiasBP_mean': (20, 150), 'HeartRate_mean': (20, 250),
    'MeanBP_mean': (20, 200), 'RespRate_mean': (4, 60), 'SpO2_mean': (50, 100),
    'SysBP_mean': (40, 300), 'Temperature_mean': (30, 42),
    'DiasBP_min': (10, 150), 'HeartRate_min': (0, 250), 'MeanBP_min': (10, 200),
    'RespRate_min': (2, 60), 'SpO2_min': (30, 100), 'SysBP_min': (30, 300),
    'Temperature_min': (28, 42),
    'DiasBP_max': (20, 200), 'HeartRate_max': (20, 300), 'MeanBP_max': (20, 250),
    'RespRate_max': (4, 80), 'SpO2_max': (50, 100), 'SysBP_max': (40, 350),
    'Temperature_max': (30, 44),
    'BUN_mean': (1, 200), 'Bilirubin_Total_mean': (0.0, 50.0),
    'Chloride_mean': (70, 140), 'Creatinine_mean': (0.1, 30.0),
    'Glucose_mean': (20, 800), 'Hematocrit_mean': (10, 70),
    'Hemoglobin_mean': (3, 22), 'Lactate_mean': (0.1, 30.0),
    'Platelet_Count_mean': (5, 1200), 'Potassium_mean': (1.5, 10.0),
    'Sodium_mean': (110, 170), 'WBC_mean': (0.1, 100.0),
    'BUN_min': (1, 200), 'Bilirubin_Total_min': (0.0, 50.0),
    'Chloride_min': (70, 140), 'Creatinine_min': (0.1, 30.0),
    'Glucose_min': (20, 800), 'Hematocrit_min': (10, 70),
    'Hemoglobin_min': (3, 22), 'Lactate_min': (0.1, 30.0),
    'Platelet_Count_min': (5, 1200), 'Potassium_min': (1.5, 10.0),
    'Sodium_min': (110, 170), 'WBC_min': (0.1, 100.0),
    'BUN_max': (1, 200), 'Bilirubin_Total_max': (0.0, 50.0),
    'Chloride_max': (70, 140), 'Creatinine_max': (0.1, 30.0),
    'Glucose_max': (20, 800), 'Hematocrit_max': (10, 70),
    'Hemoglobin_max': (3, 22), 'Lactate_max': (0.1, 30.0),
    'Platelet_Count_max': (5, 1200), 'Potassium_max': (1.5, 10.0),
    'Sodium_max': (110, 170), 'WBC_max': (0.1, 100.0),
}

# ===== A/B/C feature taxonomy (NEW in v2.1) =====
# Built from the Phase-1 diagnostic pipeline of the IEEE 2026 paper.
# When a classified feature appears among the patient's top SHAP drivers,
# the relevant clinical caution is rendered automatically.
FEATURE_TAXONOMY = {
    # A_candidate: aligned Spearman is reversed -> possible treatment confounding
    'Hematocrit_min':       'A',
    'WBC_max':              'A',
    'RespRate_max':         'A',
    'Bilirubin_Total_max':  'A',
    'Creatinine_mean':      'A',
    # B: empirically non-monotone (U-shape with dip depth >= 25% of range)
    'SpO2_mean':            'B',
    # C-moderate: low marginal sensitivity AND bottom-quartile SHAP rank
    'Hemoglobin_min':       'C',
    # investigate: mild violation, neither A/B/C confidently
    'Platelet_Count_min':   'investigate',
    'Temperature_max':      'investigate',
    'BUN_mean':             'investigate',
}

CAUTION_MESSAGES = {
    'A': (
        "Possible treatment-confounding (Class A): in our verifiability "
        "experiments this feature associates with mortality in the *opposite* "
        "direction of clinical expectation. The model may be partly responding "
        "to the fact that this measurement triggered (or was lowered by) "
        "treatment such as transfusion, mechanical ventilation, vasopressor "
        "infusion, or renal replacement. Interpret this SHAP driver carefully."
    ),
    'B': (
        "Inherent non-monotone relationship (Class B): in our verifiability "
        "experiments the predicted risk is U-shaped over this feature. Both "
        "extremes are associated with elevated mortality, not just the side "
        "predicted by linear clinical intuition. Re-examine the patient's "
        "value in the context of both arms of the U."
    ),
    'C': (
        "Low-sensitivity feature (Class C): in our verifiability experiments "
        "the predicted risk barely changes across the plausible range of this "
        "feature. Although it appears among the top SHAP drivers, its actual "
        "marginal influence on the prediction is small."
    ),
    'investigate': (
        "Borderline feature: showed a mild monotonicity violation in our "
        "verifiability experiments. The direction is roughly correct but not "
        "robustly so; interpret with mild caution."
    ),
}

# Self-describing headers for each taxonomy class. The first time a clinician
# sees a [Class A] tag they should not have to read the full caution body to
# know what A means -- the header itself states it.
CLASS_HEADERS = {
    'A':           ('⚠️ Class A -- Treatment-confounding suspect', 'warning'),
    'B':           ('⚠️ Class B -- Non-monotone (U-shape) risk',  'warning'),
    'C':           ('ℹ️ Class C -- Low marginal influence',        'info'),
    'investigate': ('ℹ️ Investigate -- Mild violation',            'info'),
}


def render_clinical_cautions(placeholder, cautions):
    """Render structured cautions.

    Each caution is a dict with keys:
      kind     -- 'taxonomy' (A/B/C/investigate) or 'freeform' (e.g. age 80+)
      level    -- 'warning' (yellow) or 'info' (blue)
      header   -- bold first line shown in the box
      body     -- detailed sentence(s)
      features -- (taxonomy only) comma-joined list of top SHAP features
    """
    if placeholder is None or not cautions:
        return

    has_taxonomy = any(c.get('kind') == 'taxonomy' for c in cautions)

    with placeholder.container():
        st.markdown("#### Clinical Caution Notes")

        # Permanent legend banner -- shown only when at least one A/B/C caution
        # is active, so first-time users see what the class labels mean before
        # they read any specific warning.
        if has_taxonomy:
            st.info(
                "ℹ️ **How to read the A/B/C labels below.** "
                "**A** = treatment-confounding suspect (model learned the *opposite* clinical direction). "
                "**B** = non-monotone (U-shape) risk; both extremes are dangerous. "
                "**C** = the feature appears in SHAP top-5 but its marginal influence is small. "
                "**investigate** = mild violation, interpret with light caution. "
                "See paper §IV-D for the full taxonomy."
            )

        for c in cautions:
            if c.get('kind') == 'taxonomy':
                body_md = (
                    f"**{c['header']}**  \n"
                    f"_Top SHAP driver(s): {c['features']}_  \n\n"
                    f"{c['body']}"
                )
            else:
                body_md = f"**{c['header']}**  \n\n{c['body']}"

            if c.get('level') == 'error':
                st.error(body_md)
            elif c.get('level') == 'info':
                st.info(body_md)
            else:
                st.warning(body_md)

        st.caption(
            "These notes do not change the predicted risk. They flag features whose "
            "verification behaviour suggests careful interpretation."
        )


# 4. Main Interface: Full Feature Input
st.title("ICU Mortality Risk Stratification & CDSS")
st.markdown(
    "Enter the patient's vital signs and laboratory values from the **first 24 hours** "
    "of ICU admission. All 58 clinical features are available for input."
)

# Optional taxonomy legend (for orientation)
if show_taxonomy_legend:
    with st.expander("A/B/C feature taxonomy legend", expanded=True):
        st.markdown(
            "Ten of the 16 monotonicity-prior features were classified by our "
            "Phase-1 diagnostic into one of four categories. Features not listed "
            "below either passed the verification or were not assigned a clinical "
            "monotonicity prior."
        )
        rows = []
        label_map = {'A': 'A_candidate', 'B': 'B (inherent non-monotone)',
                     'C': 'C-moderate', 'investigate': 'investigate'}
        for feat, cat in FEATURE_TAXONOMY.items():
            rows.append({'Feature': CLINICAL_NAMES.get(feat, feat),
                         'Class': label_map[cat]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

patient_data = {}

# Demographics
st.markdown("#### Demographics")
col1, col2, col3, col4 = st.columns(4)
with col1:
    patient_data['Age'] = st.number_input(
        CLINICAL_NAMES['Age'], min_value=18, max_value=120,
        value=int(DEFAULTS['Age']))

# Vital Signs - Mean
st.markdown("#### Mean Vital Signs (24h Average)")
cols = st.columns(4)
mean_features = ['HeartRate_mean', 'SysBP_mean', 'DiasBP_mean', 'MeanBP_mean',
                 'RespRate_mean', 'SpO2_mean', 'Temperature_mean']
for i, feat in enumerate(mean_features):
    lo, hi = VALID_RANGES[feat]
    with cols[i % 4]:
        patient_data[feat] = st.number_input(
            CLINICAL_NAMES[feat], min_value=float(lo), max_value=float(hi),
            value=float(DEFAULTS[feat]), step=0.1, format="%.1f")

# Vital Signs - Min
st.markdown("#### Minimum Vital Signs (24h Nadir)")
cols = st.columns(4)
min_features = ['HeartRate_min', 'SysBP_min', 'DiasBP_min', 'MeanBP_min',
                'RespRate_min', 'SpO2_min', 'Temperature_min']
for i, feat in enumerate(min_features):
    lo, hi = VALID_RANGES[feat]
    with cols[i % 4]:
        patient_data[feat] = st.number_input(
            CLINICAL_NAMES[feat], min_value=float(lo), max_value=float(hi),
            value=float(DEFAULTS[feat]), step=0.1, format="%.1f")

# Vital Signs - Max
st.markdown("#### Maximum Vital Signs (24h Peak)")
cols = st.columns(4)
max_features = ['HeartRate_max', 'SysBP_max', 'DiasBP_max', 'MeanBP_max',
                'RespRate_max', 'SpO2_max', 'Temperature_max']
for i, feat in enumerate(max_features):
    lo, hi = VALID_RANGES[feat]
    with cols[i % 4]:
        patient_data[feat] = st.number_input(
            CLINICAL_NAMES[feat], min_value=float(lo), max_value=float(hi),
            value=float(DEFAULTS[feat]), step=0.1, format="%.1f")

# Laboratory Values - Mean
st.markdown("#### Mean Laboratory Values (24h Average)")
cols = st.columns(4)
lab_mean_features = ['BUN_mean', 'Bilirubin_Total_mean', 'Chloride_mean', 'Creatinine_mean',
                     'Glucose_mean', 'Hematocrit_mean', 'Hemoglobin_mean', 'Lactate_mean',
                     'Platelet_Count_mean', 'Potassium_mean', 'Sodium_mean', 'WBC_mean']
for i, feat in enumerate(lab_mean_features):
    lo, hi = VALID_RANGES[feat]
    with cols[i % 4]:
        patient_data[feat] = st.number_input(
            CLINICAL_NAMES[feat], min_value=float(lo), max_value=float(hi),
            value=float(DEFAULTS[feat]), step=0.1, format="%.1f")

# Laboratory Values - Min
st.markdown("#### Minimum Laboratory Values (24h Nadir)")
cols = st.columns(4)
lab_min_features = ['BUN_min', 'Bilirubin_Total_min', 'Chloride_min', 'Creatinine_min',
                    'Glucose_min', 'Hematocrit_min', 'Hemoglobin_min', 'Lactate_min',
                    'Platelet_Count_min', 'Potassium_min', 'Sodium_min', 'WBC_min']
for i, feat in enumerate(lab_min_features):
    lo, hi = VALID_RANGES[feat]
    with cols[i % 4]:
        patient_data[feat] = st.number_input(
            CLINICAL_NAMES[feat], min_value=float(lo), max_value=float(hi),
            value=float(DEFAULTS[feat]), step=0.1, format="%.1f")

# Laboratory Values - Max
st.markdown("#### Maximum Laboratory Values (24h Peak)")
cols = st.columns(4)
lab_max_features = ['BUN_max', 'Bilirubin_Total_max', 'Chloride_max', 'Creatinine_max',
                    'Glucose_max', 'Hematocrit_max', 'Hemoglobin_max', 'Lactate_max',
                    'Platelet_Count_max', 'Potassium_max', 'Sodium_max', 'WBC_max']
for i, feat in enumerate(lab_max_features):
    lo, hi = VALID_RANGES[feat]
    with cols[i % 4]:
        patient_data[feat] = st.number_input(
            CLINICAL_NAMES[feat], min_value=float(lo), max_value=float(hi),
            value=float(DEFAULTS[feat]), step=0.1, format="%.1f")

# 5. Model Inference
import os
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "ensemble_mortality_newModel.pkl")

if st.button("Calculate Mortality Risk", type="primary"):
    with st.spinner("Running ensemble prediction and generating explanations..."):
        try:
            model = joblib.load(MODEL_PATH)
            patient_df = pd.DataFrame([patient_data])[FEATURE_ORDER]

            # Ensemble prediction
            risk_prob = model.predict_proba(patient_df)[0][1]
            clinical_cautions = []
            caution_placeholder = None

            if patient_data['Age'] >= 80:
                clinical_cautions.append({
                    'kind': 'freeform',
                    'level': 'warning',
                    'header': '⚠️ Age subgroup -- patient is 80 years or older',
                    'body': (
                        "In subgroup-fairness validation, the model's AUROC drops to "
                        "0.826 and ECE rises to 0.125 in patients aged 80+. "
                        "Interpret the probability estimate cautiously."
                    ),
                })

            st.markdown("---")

            # Results Display
            result_col1, result_col2 = st.columns([2, 1])

            with result_col1:
                st.markdown(f"### Predicted Mortality Risk: **{risk_prob * 100:.1f}%**")

                if risk_prob >= decision_threshold:
                    st.error(f"**HIGH RISK** (Exceeds threshold of {decision_threshold * 100:.0f}%)")
                    st.warning(
                        "**Recommendation:** Immediate clinical review. "
                        "Consider aggressive intervention or higher acuity transfer."
                    )
                else:
                    st.success(f"**LOW RISK** (Below threshold of {decision_threshold * 100:.0f}%)")
                    st.info("**Recommendation:** Continue standard ICU monitoring protocol.")

                st.caption(
                    "Probability scale assumes the calibration profile reported in our paper "
                    "(MIMIC ECE 0.090 raw, 0.006 after Platt; eICU ECE 0.167 raw, 0.045 after Platt). "
                    "Component-level recalibration is recommended before any threshold-based "
                    "clinical action."
                )

            # ---- Verification Panel ----
            if show_verification:
                with result_col2:
                    st.markdown("#### Verification Indicators")

                    # Per-model predictions for agreement check
                    xgb_estimator = model.estimators_[0]
                    mlp_estimator = model.estimators_[1]
                    xgb_prob = xgb_estimator.predict_proba(patient_df)[0][1]
                    mlp_prob = mlp_estimator.predict_proba(patient_df)[0][1]
                    model_disagreement = abs(xgb_prob - mlp_prob)

                    st.markdown(f"- XGBoost: **{xgb_prob*100:.1f}%**")
                    st.markdown(f"- MLP: **{mlp_prob*100:.1f}%**")
                    st.markdown(f"- Disagreement: **{model_disagreement*100:.1f}%**")

                    if model_disagreement < 0.10:
                        st.success("Model Agreement: HIGH (consensus)")
                    elif model_disagreement < 0.20:
                        st.warning("Model Agreement: MODERATE")
                    else:
                        st.error("Model Agreement: LOW (review recommended)")

                    # Perturbation stability check (quick 10-sample test)
                    rng = np.random.RandomState(0)
                    perturbation_risks = []
                    for _ in range(10):
                        noise = rng.randn(1, len(FEATURE_ORDER)) * 0.02
                        perturbed = patient_df.values + noise * patient_df.values
                        perturbed_df = pd.DataFrame(perturbed, columns=FEATURE_ORDER)
                        p = model.predict_proba(perturbed_df)[0][1]
                        perturbation_risks.append(p)

                    stability_std = np.std(perturbation_risks)
                    st.markdown(f"- Prediction Std (2% noise): **{stability_std*100:.2f}%**")
                    if stability_std < 0.02:
                        st.success("Prediction Stability: HIGH")
                    elif stability_std < 0.05:
                        st.warning("Prediction Stability: MODERATE")
                    else:
                        st.error("Prediction Stability: LOW")

                    caution_placeholder = st.empty()

            # ---- SHAP Explainability ----
            with st.expander("How did the AI make this decision? (SHAP Explanation)", expanded=True):
                st.markdown("""
                **Understanding the AI's Logic:**
                * **Baseline (E[f(X)]):** The average mortality risk baseline across the training population.
                * **Red arrows:** Values pushing this patient's risk *higher* than baseline.
                * **Blue arrows:** Protective factors pulling risk *lower*.
                """)

                try:
                    xgb_model = None
                    preprocessor = None

                    if hasattr(model, 'estimators_'):
                        first_estimator = model.estimators_[0]
                        if hasattr(first_estimator, 'named_steps'):
                            for pre_name in ['preprocessor', 'pre']:
                                if pre_name in first_estimator.named_steps:
                                    preprocessor = first_estimator.named_steps[pre_name]
                                    break
                            for clf_name in ['classifier', 'clf']:
                                if clf_name in first_estimator.named_steps:
                                    xgb_model = first_estimator.named_steps[clf_name]
                                    break
                        else:
                            xgb_model = first_estimator

                    if preprocessor is not None and xgb_model is not None:
                        patient_transformed = preprocessor.transform(patient_df)
                        explainer = shap.TreeExplainer(xgb_model)
                        shap_values = explainer(patient_transformed)
                        shap_values.feature_names = [CLINICAL_NAMES[f] for f in FEATURE_ORDER]

                        fig, ax = plt.subplots(figsize=(10, 6))
                        shap.plots.waterfall(shap_values[0], show=False)
                        st.pyplot(fig)
                        plt.clf()

                        # ===== A/B/C taxonomy-driven cautions (NEW in v2.1) =====
                        # Replaces the previous SpO2-only hardcoded check.
                        shap_importance = np.abs(shap_values.values[0])
                        top_idx = np.argsort(shap_importance)[-5:][::-1]
                        top_features = [FEATURE_ORDER[i] for i in top_idx]

                        # Group flagged features by class so we render one caution per class
                        flagged_by_class = {}
                        for feat in top_features:
                            cat = FEATURE_TAXONOMY.get(feat)
                            if cat is not None:
                                flagged_by_class.setdefault(cat, []).append(
                                    CLINICAL_NAMES.get(feat, feat)
                                )

                        # Order: A first (most clinically actionable), then B, C, investigate
                        for cat in ('A', 'B', 'C', 'investigate'):
                            if cat in flagged_by_class:
                                header_text, level = CLASS_HEADERS[cat]
                                clinical_cautions.append({
                                    'kind': 'taxonomy',
                                    'level': level,
                                    'header': header_text,
                                    'features': ", ".join(flagged_by_class[cat]),
                                    'body': CAUTION_MESSAGES[cat],
                                })

                except Exception as e:
                    st.error(f"Failed to generate SHAP plot: {e}")

            if show_verification:
                render_clinical_cautions(caution_placeholder, clinical_cautions)

        except Exception as e:
            st.error(f"Prediction error: {e}. Check that MODEL_PATH is correct.")
