import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="4Ps Child Beneficiaries Analytics",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------
# Data Generation / Loading (DSWD 4Ps Schema)
# ---------------------------------------------------------
@st.cache_data
def generate_4ps_child_data(n_rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic dataset reflecting DSWD 4Ps child beneficiary metrics

    across Philippine regions, age brackets, and program compliance indicators.
    """
    rng = np.random.default_rng(seed)

    regions = [
        "NCR",
        "CAR",
        "Region I",
        "Region II",
        "Region III",
        "Region IV-A",
        "MIMAROPA",
        "Region V",
        "Region VI",
        "Region VII",
        "Region VIII",
        "Region IX",
        "Region X",
        "Region XI",
        "Region XII",
        "Caraga",
        "BARMM",
    ]
    region_weights = np.array([
        0.05,
        0.02,
        0.05,
        0.03,
        0.07,
        0.08,
        0.04,
        0.09,
        0.08,
        0.07,
        0.07,
        0.07,
        0.06,
        0.06,
        0.06,
        0.04,
        0.06,
    ])
    region_weights /= region_weights.sum()

    selected_regions = rng.choice(regions, size=n_rows, p=region_weights)
    area_type = rng.choice(
        ["Rural", "Urban", "GIDA"], size=n_rows, p=[0.62, 0.25, 0.13]
    )
    sex = rng.choice(["Female", "Male"], size=n_rows, p=[0.51, 0.49])
    age = rng.integers(0, 19, size=n_rows)

    def map_grade_level(a):
        if a <= 2:
            return "0-2 yrs (Health Monitoring)"
        elif a <= 5:
            return "Daycare / Kindergarten"
        elif a <= 11:
            return "Elementary"
        elif a <= 15:
            return "Junior High School"
        else:
            return "Senior High School"

    grade_level = [map_grade_level(a) for a in age]
    registered_children_in_hh = rng.choice(
        [1, 2, 3], size=n_rows, p=[0.28, 0.42, 0.30]
    )
    monthly_hh_income_php = np.round(rng.normal(7800, 2400, size=n_rows)).clip(
        2000, 16500
    )
    fds_attendance_rate = np.round(rng.beta(8, 1.5, size=n_rows) * 100, 1)
    health_checkup_compliance = np.round(rng.beta(7.5, 1.8, size=n_rows) * 100, 1)
    school_attendance_rate = np.round(rng.beta(8.5, 1.6, size=n_rows) * 100, 1)
    years_in_program = rng.integers(1, 11, size=n_rows)

    # Synthetic probability of full program retention & compliance (Target = 1)
    logit = (
        -4.2
        + 0.045 * school_attendance_rate
        + 0.030 * health_checkup_compliance
        + 0.025 * fds_attendance_rate
        - 0.35 * (area_type == "GIDA").astype(float)
        - 0.04 * (age >= 16).astype(float)
        + 0.00008 * monthly_hh_income_php
        + rng.normal(0, 0.55, size=n_rows)
    )
    prob_retained = 1 / (1 + np.exp(-logit))
    retained_compliant_status = (prob_retained >= 0.55).astype(int)

    # Annual grant disbursed per child (PHP) based on grade level & compliance
    base_grant = np.where(
        age <= 5, 3600, np.where(age <= 11, 3600, np.where(age <= 15, 6000, 8400))
    )
    annual_grant_php = np.where(
        retained_compliant_status == 1,
        base_grant,
        np.round(base_grant * rng.uniform(0.3, 0.7, size=n_rows)),
    )

    df = pd.DataFrame({
        "Child_ID": [f"4PS-CH-{100000 + i}" for i in range(n_rows)],
        "Region": selected_regions,
        "Area_Classification": area_type,
        "Sex": sex,
        "Age": age,
        "Education_Stage": grade_level,
        "Registered_Children_In_HH": registered_children_in_hh,
        "Monthly_HH_Income_PHP": monthly_hh_income_php,
        "School_Attendance_Pct": school_attendance_rate,
        "Health_Compliance_Pct": health_checkup_compliance,
        "FDS_Attendance_Pct": fds_attendance_rate,
        "Years_In_Program": years_in_program,
        "Annual_Grant_Received_PHP": annual_grant_php,
        "Full_Compliance_Retention": retained_compliant_status,
    })
    return df


# ---------------------------------------------------------
# Sidebar Controls & Data Upload
# ---------------------------------------------------------
st.sidebar.title("4Ps Analytics Controls")
data_source = st.sidebar.radio(
    "Select Data Source", ["Built-in 4Ps Sample Dataset", "Upload Custom CSV"]
)

if data_source == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader("Upload 4Ps CSV File", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Awaiting CSV upload. Using built-in 4Ps dataset in the meantime.")
        df = generate_4ps_child_data()
else:
    sample_size = st.sidebar.slider("Sample Size (Child Records)", 500, 10000, 2500, 500)
    df = generate_4ps_child_data(n_rows=sample_size)

# Regional Filter for Descriptive View
selected_regions = st.sidebar.multiselect(
    "Filter by Region (Descriptive View)",
    options=sorted(df["Region"].unique()),
    default=sorted(df["Region"].unique()),
)
filtered_df = df[df["Region"].isin(selected_regions)]

# ---------------------------------------------------------
# Header & Top KPI Summary
# ---------------------------------------------------------
st.title("Pantawid Pamilyang Pilipino Program (4Ps) Child Beneficiaries Analytics")
st.markdown(
    "Descriptive distribution, multi-model predictive evaluation, comparison matrix, "
    "and ROC / Confusion Matrix diagnostics for 4Ps child beneficiaries."
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Monitored Child Beneficiaries", f"{len(filtered_df):,}")
col2.metric(
    "Full Compliance Rate",
    f"{filtered_df['Full_Compliance_Retention'].mean() * 100:.1f}%",
)
col3.metric(
    "Avg. School Attendance",
    f"{filtered_df['School_Attendance_Pct'].mean():.1f}%",
)
col4.metric(
    "Total Annual Grants (PHP)",
    f"₱{filtered_df['Annual_Grant_Received_PHP'].sum():,.0f}",
)

st.divider()

# ---------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------
tab_desc, tab_pred, tab_comp, tab_roc = st.tabs([
    "1. Descriptive Analytics",
    "2. Predictive Analytics & Simulator",
    "3. Model Comparison Matrix",
    "4. ROC Curve & Confusion Matrix",
])

# =========================================================
# TAB 1: DESCRIPTIVE ANALYTICS
# =========================================================
with tab_desc:
    st.subheader("Regional & Demographic Breakdown of 4Ps Child Beneficiaries")

    c1, c2 = st.columns(2)
    with c1:
        reg_counts = (
            filtered_df.groupby("Region")
            .size()
            .reset_index(name="Child_Beneficiaries")
            .sort_values("Child_Beneficiaries", ascending=True)
        )
        fig_reg = px.bar(
            reg_counts,
            x="Child_Beneficiaries",
            y="Region",
            orientation="h",
            title="Number of 4Ps Child Beneficiaries by Region",
            color="Child_Beneficiaries",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    with c2:
        stage_sex = (
            filtered_df.groupby(["Education_Stage", "Sex"])
            .size()
            .reset_index(name="Count")
        )
        fig_stage = px.bar(
            stage_sex,
            x="Education_Stage",
            y="Count",
            color="Sex",
            barmode="group",
            title="Child Beneficiaries by Education Stage & Sex",
        )
        st.plotly_chart(fig_stage, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        area_comp = (
            filtered_df.groupby("Area_Classification")[
                ["School_Attendance_Pct", "Health_Compliance_Pct", "FDS_Attendance_Pct"]
            ]
            .mean()
            .reset_index()
            .melt(
                id_vars="Area_Classification",
                var_name="Metric",
                value_name="Average_Pct",
            )
        )
        fig_area = px.bar(
            area_comp,
            x="Area_Classification",
            y="Average_Pct",
            color="Metric",
            barmode="group",
            title="Mean Compliance Rates by Area Classification (Rural, Urban, GIDA)",
        )
        st.plotly_chart(fig_area, use_container_width=True)

    with c4:
        st.markdown("**Summary Statistics (Numerical Indicators)**")
        desc_stats = filtered_df[
            [
                "Age",
                "Registered_Children_In_HH",
                "Monthly_HH_Income_PHP",
                "School_Attendance_Pct",
                "Health_Compliance_Pct",
                "FDS_Attendance_Pct",
                "Annual_Grant_Received_PHP",
            ]
        ].describe().T[["count", "mean", "std", "min", "50%", "max"]]
        st.dataframe(desc_stats.style.format("{:.2f}"), use_container_width=True)

# =========================================================
# MODEL TRAINING PIPELINE (Shared across Tabs 2, 3, 4)
# =========================================================
feature_cols = [
    "Region",
    "Area_Classification",
    "Sex",
    "Age",
    "Education_Stage",
    "Registered_Children_In_HH",
    "Monthly_HH_Income_PHP",
    "School_Attendance_Pct",
    "Health_Compliance_Pct",
    "FDS_Attendance_Pct",
    "Years_In_Program",
]
target_col = "Full_Compliance_Retention"

X = df[feature_cols]
y = df[target_col]

categorical_features = ["Region", "Area_Classification", "Sex", "Education_Stage"]
numeric_features = [c for c in feature_cols if c not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, random_state=42),
}

test_size = st.sidebar.slider("Test Split Ratio (Predictive Models)", 0.15, 0.40, 0.25, 0.05)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

trained_pipelines = {}
metrics_rows = []
roc_data = {}
conf_matrices = {}

for name, clf in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    trained_pipelines[name] = pipe
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc_val)
    conf_matrices[name] = confusion_matrix(y_test, y_pred)

    metrics_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall (Sensitivity)": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": auc_val,
    })

comparison_df = pd.DataFrame(metrics_rows).sort_values("ROC-AUC", ascending=False)

# =========================================================
# TAB 2: PREDICTIVE ANALYTICS & SIMULATOR
# =========================================================
with tab_pred:
    st.subheader("Predict Child Beneficiary Retention & Program Compliance")
    st.markdown(
        "Simulate an individual 4Ps child beneficiary profile to estimate the probability "
        "of maintaining full health/education compliance."
    )

    with st.form("prediction_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            in_region = st.selectbox("Region", sorted(df["Region"].unique()))
            in_area = st.selectbox("Area Classification", ["Rural", "Urban", "GIDA"])
            in_sex = st.selectbox("Sex", ["Female", "Male"])
            in_age = st.number_input("Child Age (0–18)", min_value=0, max_value=18, value=10)
        with p2:
            in_stage = st.selectbox(
                "Education Stage",
                [
                    "0-2 yrs (Health Monitoring)",
                    "Daycare / Kindergarten",
                    "Elementary",
                    "Junior High School",
                    "Senior High School",
                ],
                index=2,
            )
            in_children = st.selectbox("Registered 4Ps Children in HH", [1, 2, 3], index=1)
            in_income = st.number_input(
                "Monthly Household Income (PHP)", min_value=1000, max_value=25000, value=7500, step=500
            )
            in_years = st.slider("Years in 4Ps Program", 1, 10, 4)
        with p3:
            in_school = st.slider("School Attendance Rate (%)", 50.0, 100.0, 88.0, 0.5)
            in_health = st.slider("Health Checkup Compliance (%)", 50.0, 100.0, 85.0, 0.5)
            in_fds = st.slider("Parent FDS Attendance Rate (%)", 50.0, 100.0, 90.0, 0.5)
            chosen_model = st.selectbox("Predictive Model", list(models.keys()), index=3)

        submitted = st.form_submit_button("Run Compliance Prediction")

    if submitted:
        input_df = pd.DataFrame([{
            "Region": in_region,
            "Area_Classification": in_area,
            "Sex": in_sex,
            "Age": in_age,
            "Education_Stage": in_stage,
            "Registered_Children_In_HH": in_children,
            "Monthly_HH_Income_PHP": in_income,
            "School_Attendance_Pct": in_school,
            "Health_Compliance_Pct": in_health,
            "FDS_Attendance_Pct": in_fds,
            "Years_In_Program": in_years,
        }])
        selected_pipe = trained_pipelines[chosen_model]
        prob = selected_pipe.predict_proba(input_df)[0][1]
        pred = selected_pipe.predict(input_df)[0]

        res_c1, res_c2 = st.columns(2)
        res_c1.metric("Predicted Full Compliance Probability", f"{prob * 100:.2f}%")
        if pred == 1:
            res_c2.success("Classification: **Retained & Fully Compliant (Low Risk)**")
        else:
            res_c2.warning("Classification: **At-Risk of Non-Compliance / Grant Deduction**")

# =========================================================
# TAB 3: MODEL COMPARISON MATRIX
# =========================================================
with tab_comp:
    st.subheader("Predictive Model Comparison Matrix")
    st.markdown(
        "Side-by-side benchmark across classification algorithms trained on the 4Ps child dataset."
    )

    styled_comp = comparison_df.style.highlight_max(
        subset=["Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score", "ROC-AUC"],
        color="#d4edda",
    ).format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall (Sensitivity)": "{:.4f}",
        "F1-Score": "{:.4f}",
        "ROC-AUC": "{:.4f}",
    })
    st.dataframe(styled_comp, use_container_width=True, hide_index=True)

    melted_comp = comparison_df.melt(
        id_vars="Model", var_name="Evaluation_Metric", value_name="Score"
    )
    fig_comp = px.bar(
        melted_comp,
        x="Evaluation_Metric",
        y="Score",
        color="Model",
        barmode="group",
        range_y=[0, 1.05],
        title="Visual Comparison Matrix Across Evaluation Metrics",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

# =========================================================
# TAB 4: ROC CURVE & CONFUSION MATRIX
# =========================================================
with tab_roc:
    st.subheader("ROC Curve Comparison & Classification Confusion Matrices")

    roc_col, cm_col = st.columns([1.2, 1])

    with roc_col:
        fig_roc = go.Figure()
        for name, (fpr, tpr, auc_val) in roc_data.items():
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.3f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Random Classifier (AUC = 0.500)",
            )
        )
        fig_roc.update_layout(
            title="Receiver Operating Characteristic (ROC) Curves",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Sensitivity / Recall)",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1.02]),
            legend=dict(x=0.45, y=0.05),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with cm_col:
        cm_model = st.selectbox(
            "Select Model for Confusion Matrix",
            list(models.keys()),
            index=0,
        )
        cm = conf_matrices[cm_model]
        cm_labels = ["At-Risk / Non-Compliant (0)", "Compliant / Retained (1)"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=cm_labels,
            y=cm_labels,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
            title=f"Confusion Matrix — {cm_model}",
        )
        st.plotly_chart(fig_cm, use_container_width=True)
