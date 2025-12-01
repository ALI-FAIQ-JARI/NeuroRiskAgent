# ms_app.py
# ==========================================
# NeuroRisk Agent – Multiple Sclerosis Explainable AI Dashboard
# Logistic Regression + SHAP + LLM Agent (Gemini)
# ==========================================

import warnings
import os

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Optional: silence sklearn version warnings in the UI
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# ==========================================
# Bridge Streamlit secrets → environment for Gemini
# (so neuro_agent.py can read GEMINI_API_KEY via os.getenv)
# ==========================================
if "GEMINI_API_KEY" in st.secrets and not os.getenv("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

# Now import backend + LLM orchestration (which uses GEMINI_API_KEY)
import tools as ms_tools            # backend utilities
import neuro_agent                  # LLM orchestration (NeuroRisk Agent)
# ===============================
# BASE DIR & ASSET PATHS
# ===============================
BASE_DIR = os.path.dirname(__file__)
ALI_IMG_PATH = os.path.join(BASE_DIR, "assets", "ali_portrait_bw.png")
SUPERVISOR_IMG_PATH = os.path.join(BASE_DIR, "assets", "supervisor_portrait_bw.png")

# ===============================
# THEME COLORS (YOUR PALETTE)
# ===============================
C = {
    "background": "#050816",   # Deep navy
    "surface":    "#0B1120",   # Card surface
    "primary":    "#9414D1",   # AI purple
    "secondary":  "#03B2ED",   # Neon cyan
    "accent":     "#FD59CA",   # Neon pink
    "text":       "#E5E7EB",   # Main text
    "muted":      "#9CA3AF",   # Muted text
    "success":    "#22C55E",   # Normal
    "danger":     "#EF4444",   # MS+
    "shap_pos":   "#03B2ED",   # SHAP +
    "shap_neg":   "#FD59CA",   # SHAP -,
}


# ===============================
# STREAMLIT PAGE CONFIG & CSS
# ===============================
st.set_page_config(
    page_title="NeuroRisk Agent – MS Explainable AI",
    page_icon="🧠",
    layout="wide",
)

# Custom dark theme CSS
st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {C["background"]};
        color: {C["text"]};
    }}
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 1.2rem;
    }}
    .big-title {{
        font-size: 2.1rem;
        font-weight: 800;
        color: {C["text"]};
    }}
    .subtitle {{
        font-size: 0.95rem;
        color: {C["muted"]};
    }}
    .card {{
        background-color: {C["surface"]};
        padding: 1rem 1.2rem;
        border-radius: 0.9rem;
        border: 1px solid #111827;
    }}
    .metric-label {{
        font-size: 0.8rem;
        color: {C["muted"]};
    }}
    .metric-value {{
        font-size: 1.4rem;
        font-weight: 700;
        color: {C["text"]};
    }}
    .risk-badge {{
        display: inline-block;
        padding: 0.2rem 0.8rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }}
    .risk-low {{
        background-color: rgba(34,197,94,0.15);
        color: {C["success"]};
    }}
    .risk-med {{
        background-color: rgba(253,89,202,0.12);
        color: {C["accent"]};
    }}
    .risk-high {{
        background-color: rgba(239,68,68,0.18);
        color: {C["danger"]};
    }}
    .chat-card {{
        background-color: {C["surface"]};
        padding: 0.9rem 1.1rem;
        border-radius: 0.8rem;
        border: 1px solid #111827;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
    }}
    .chat-user {{
        color: {C["accent"]};
        font-weight: 600;
    }}
    .chat-assistant {{
        color: {C["text"]};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ===============================
# CACHING BACKEND
# ===============================

@st.cache_resource
def get_backend():
    """
    Simple contract:
    ms_tools.load_data_and_model() -> (df, pipe, explainer)
    """
    df, pipe, explainer = ms_tools.load_data_and_model()
    return df, pipe, explainer


@st.cache_data
def get_patient_df():
    # use backend function from tools.py
    return ms_tools.get_patient_list()


@st.cache_data
def get_cohort_stats():
    # use backend function from tools.py
    return ms_tools.cohort_stats()


# ===============================
# HELPER FUNCTIONS
# ===============================
def risk_label(prob: float):
    """Return (label, css-class) based on probability."""
    if prob < 0.30:
        return "Low", "risk-low"
    elif prob < 0.70:
        return "Moderate", "risk-med"
    else:
        return "High", "risk-high"


def plot_shap_bar(shap_df: pd.DataFrame, max_features: int = 8):
    """Create Matplotlib bar plot for SHAP values using your color theme."""
    shap_df = shap_df.copy()
    shap_df = shap_df.sort_values("abs_shap", ascending=True).tail(max_features)

    features = shap_df["feature"].values
    values = shap_df["shap_value"].values

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor(C["surface"])
    ax.set_facecolor(C["surface"])

    y_pos = np.arange(len(features))

    colors = [C["shap_pos"] if v > 0 else C["shap_neg"] for v in values]
    ax.barh(y_pos, values, color=colors)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, color=C["text"], fontsize=9)
    ax.set_xlabel("SHAP value (impact on log-odds of CDMS)", color=C["muted"], fontsize=9)
    ax.tick_params(colors=C["muted"])
    for spine in ax.spines.values():
        spine.set_color("#1F2933")

    plt.tight_layout()
    return fig


def metric_card(label, value, help_text=None):
    """Small metric-like card using HTML."""
    st.markdown(
        f"""
        <div class="card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {'<div class="subtitle">' + help_text + '</div>' if help_text else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_global_coefficients(pipe, feature_cols, max_features: int = 10):
    """
    Extract global feature importance from Logistic Regression coefficients,
    and draw a horizontal bar plot.
    """
    from sklearn.linear_model import LogisticRegression

    lr = None
    if hasattr(pipe, "named_steps"):
        for step in pipe.named_steps.values():
            if isinstance(step, LogisticRegression):
                lr = step
                break

    if lr is None or not hasattr(lr, "coef_"):
        return None

    coefs = lr.coef_[0]
    df_coef = pd.DataFrame(
        {"feature": feature_cols, "coef": coefs}
    )
    df_coef["abs_coef"] = df_coef["coef"].abs()
    df_coef = df_coef.sort_values("abs_coef", ascending=True).tail(max_features)

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor(C["surface"])
    ax.set_facecolor(C["surface"])

    y_pos = np.arange(len(df_coef))
    colors = [C["shap_pos"] if v > 0 else C["shap_neg"] for v in df_coef["coef"].values]

    ax.barh(y_pos, df_coef["coef"].values, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_coef["feature"].values, color=C["text"], fontsize=9)
    ax.set_xlabel("Logistic Regression Coefficient (CDMS class)", color=C["muted"], fontsize=9)
    ax.tick_params(colors=C["muted"])
    for spine in ax.spines.values():
        spine.set_color("#1F2933")

    plt.tight_layout()
    return fig


# ===============================
# HEADER
# ===============================
st.markdown(
    """
    <div style="margin-bottom: 1rem;">
      <div class="big-title">🧠 NeuroRisk Agent – MS Explainable AI</div>
      <div class="subtitle">
        Logistic Regression + SHAP + LLM · CDMS vs Non-CDMS · Research-Grade Clinical Decision Support
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

df, pipe, explainer = get_backend()
patient_df = get_patient_df()
cohort = get_cohort_stats()

# feature columns (for plots / global coefficients)
feature_cols = [c for c in df.columns if c not in ["group", "patient_id"]]


# ===============================
# LAYOUT: SIDEBAR
# ===============================
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "",
    [
        "NeuroRisk Agent (Chat)",
        "Overview",
        "Single Patient",
        "SHAP Explanation",
        "Case Report (LLM)",
        "Cohort & Risk Ranking",
        "What-if Simulation",
        "Model Card",
        "About",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    <div class="subtitle">
    <b>Dataset:</b> {df.shape[0]} patients · {df.shape[1]-2} features<br>
    <b>Model:</b> Logistic Regression pipeline<br>
    <b>Note:</b> For research & educational use – not a standalone diagnostic tool.
    </div>
    """,
    unsafe_allow_html=True,
)


# ===============================
# PAGE: NEURORISK AGENT CHAT
# ===============================
if page == "NeuroRisk Agent (Chat)":
    st.markdown("### 💬 NeuroRisk Agent – LLM Clinical Assistant")

    st.markdown(
        """
        <div class="subtitle">
        Ask natural-language questions about the MS cohort, single-patient risk,
        SHAP explanations, or what-if scenarios. NeuroRisk Agent will internally
        call the appropriate Python tools (prediction, SHAP, cohort stats, what-if)
        and return a clinically-focused explanation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello, I'm **NeuroRisk Agent**. "
                    "I can explain CDMS risk for individual patients, summarize cohort statistics, "
                    "list top risk drivers, and run what-if scenarios.\n\n"
                    "Examples you can try:\n"
                    "- *Explain CDMS risk for patient 5 in a clear, clinical way.*\n"
                    "- *For patient 5, what are the top MRI features increasing risk?*\n"
                    "- *Summarize CDMS prevalence and mean predicted risk in this dataset.*\n"
                    "- *If patient 10 had no infratentorial lesions, how would risk change?*"
                ),
            }
        ]

    # Render history
    for msg in st.session_state["chat_history"]:
        role = msg["role"]
        if role == "user":
            st.markdown(
                f"<div class='chat-card'><span class='chat-user'>You:</span><br>{msg['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='chat-card'><span class='chat-assistant'>NeuroRisk Agent:</span><br>{msg['content']}</div>",
                unsafe_allow_html=True,
            )

    # Chat input
    user_query = st.chat_input("Type a question about CDMS risk, SHAP, or the cohort...")

    if user_query:
        # Add user message
        st.session_state["chat_history"].append(
            {"role": "user", "content": user_query}
        )
        st.markdown(
            f"<div class='chat-card'><span class='chat-user'>You:</span><br>{user_query}</div>",
            unsafe_allow_html=True,
        )

        # Get agent reply
        with st.spinner("NeuroRisk Agent is thinking..."):
            reply = neuro_agent.run_neurorisk_agent(user_query)

        st.session_state["chat_history"].append(
            {"role": "assistant", "content": reply}
        )
        st.markdown(
            f"<div class='chat-card'><span class='chat-assistant'>NeuroRisk Agent:</span><br>{reply}</div>",
            unsafe_allow_html=True,
        )


# ===============================
# PAGE: OVERVIEW
# ===============================
elif page == "Overview":
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Patients",
            f"{cohort['n_patients']}",
            "After cleaning + outlier removal",
        )
    with col2:
        metric_card(
            "CDMS Cases",
            f"{cohort['n_cdms']}",
            "Positive (group = 1)",
        )
    with col3:
        metric_card(
            "Non-CDMS Cases",
            f"{cohort['n_non_cdms']}",
            "Negative (group = 2)",
        )
    with col4:
        metric_card(
            "CDMS Prevalence",
            f"{cohort['cdms_prevalence']*100:.1f}%",
            "Based on dataset labels",
        )

    st.markdown("")

    st.markdown("#### Dataset Snapshot")
    st.dataframe(
        patient_df.head(15),
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("#### Predicted Risk Distribution (Model Output)")

    probs = ms_tools.rank_risk(k=cohort["n_patients"])["proba_cdms"].values
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor(C["surface"])
    ax.set_facecolor(C["surface"])
    ax.hist(probs, bins=15, color=C["secondary"], alpha=0.8, edgecolor="#020617")
    ax.set_xlabel("Predicted probability of CDMS", color=C["muted"])
    ax.set_ylabel("Count", color=C["muted"])
    ax.tick_params(colors=C["muted"])
    for spine in ax.spines.values():
        spine.set_color("#1F2933")
    st.pyplot(fig)

    st.markdown(
        """
        <div class="subtitle">
        This histogram shows the distribution of predicted CDMS risk across the cohort,
        using the final Logistic Regression pipeline.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===============================
# PAGE: SINGLE PATIENT
# ===============================
elif page == "Single Patient":
    st.markdown("### 🔎 Single Patient Prediction")

    pid_list = patient_df["patient_id"].tolist()
    selected_pid = st.selectbox("Select patient ID", pid_list, index=0)

    info = ms_tools.predict_patient(int(selected_pid))
    row = patient_df[patient_df["patient_id"] == selected_pid].iloc[0]

    prob = info["proba_cdms"]
    pred = info["pred_label"]
    true = info["true_label"]
    r_label, r_class = risk_label(prob)

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown("#### Patient Overview")
        st.markdown(
            f"""
            <div class="card">
            <b>Patient ID:</b> MS-{selected_pid:03d}<br>
            <b>Age:</b> {row['Age']} &nbsp;|&nbsp; <b>Gender:</b> {row['Gender']}<br>
            <b>Schooling:</b> {row['Schooling']} years<br>
            <b>True Label:</b> {"CDMS (1)" if true == 1 else "Non-CDMS (2)"}<br><br>
            <span class="risk-badge {r_class}">Risk Level: {r_label.upper()}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown("#### Model Output")

        st.markdown(
            f"""
            <div class="card">
              <div class="metric-label">Probability of CDMS (group=1)</div>
              <div class="metric-value">{prob:.3f}</div>
              <div class="subtitle">
                Predicted class: <b>{pred}</b> &nbsp;&nbsp;|&nbsp;&nbsp;
                Ground truth: <b>{true}</b>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.markdown("Model confidence")
        figp, axp = plt.subplots(figsize=(4, 0.6))
        figp.patch.set_facecolor(C["surface"])
        axp.set_facecolor(C["surface"])
        axp.barh([0], [prob], color=C["danger"] if prob >= 0.5 else C["success"])
        axp.set_xlim(0, 1)
        axp.set_yticks([])
        axp.set_xticks([0, 0.5, 1])
        axp.set_xticklabels(["0", "0.5", "1"], color=C["muted"], fontsize=8)
        for spine in axp.spines.values():
            spine.set_color("#1F2933")
        st.pyplot(figp)

    st.markdown("---")
    st.markdown(
        """
        <div class="subtitle">
        This page shows the model’s prediction for a single patient, together with
        their demographic summary and risk level. For feature-level explanation, go to
        the “SHAP Explanation” tab or ask the NeuroRisk Agent in the chat tab.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===============================
# PAGE: SHAP EXPLANATION
# ===============================
elif page == "SHAP Explanation":
    st.markdown("### 🧬 SHAP Feature Contribution (Local Explanation)")

    pid_list = patient_df["patient_id"].tolist()
    selected_pid = st.selectbox("Select patient ID for explanation", pid_list, index=0)

    res = ms_tools.explain_patient(int(selected_pid))
    if isinstance(res, tuple):
        info, shap_df = res
    elif isinstance(res, dict) and "shap_df" in res:
        info = {k: v for k, v in res.items() if k != "shap_df"}
        shap_df = res["shap_df"]
    else:
        st.error("Unexpected format returned by explain_patient(). Please adjust tools.py.")
        st.stop()

    prob = info["proba_cdms"]
    r_label, r_class = risk_label(prob)

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("#### Local SHAP Bar Plot")
        fig = plot_shap_bar(shap_df, max_features=8)
        st.pyplot(fig)

    with col2:
        st.markdown("#### Prediction Summary")
        st.markdown(
            f"""
            <div class="card">
            <b>Patient ID:</b> MS-{info['patient_id']:03d}<br>
            <b>Predicted Probability (CDMS):</b> {prob:.3f}<br>
            <b>Predicted Class:</b> {info['pred_label']}<br>
            <b>True Class:</b> {info['true_label']}<br><br>
            <span class="risk-badge {r_class}">Risk Level: {r_label.upper()}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.markdown("Top contributing features (local):")
        top_shap = shap_df.sort_values("abs_shap", ascending=False).head(8)
        st.dataframe(
            top_shap,
            use_container_width=True,
        )

        # --- NEW: Download full SHAP table as CSV ---
        shap_sorted = shap_df.sort_values("abs_shap", ascending=False)
        csv_shap = shap_sorted.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"⬇️ Download full SHAP table for patient MS-{info['patient_id']:03d} (CSV)",
            data=csv_shap,
            file_name=f"patient_MS_{int(info['patient_id']):03d}_shap_values.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.markdown(
        """
        <div class="subtitle">
        SHAP values quantify how much each feature pushed the model toward higher or lower
        CDMS risk for this specific patient. Positive SHAP → higher predicted risk, negative SHAP → lower risk.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===============================
# PAGE: CASE REPORT (LLM)
# ===============================
elif page == "Case Report (LLM)":
    st.markdown("### 📝 LLM Case Report Generator")

    st.markdown(
        """
        <div class="subtitle">
        Generate a structured, LLM-written clinical case note for a selected patient.
        NeuroRisk Agent will internally call the appropriate tools (prediction / SHAP)
        and return a neurology-style summary of CDMS risk drivers.
        </div>
        """,
        unsafe_allow_html=True,
    )

    pid_list = patient_df["patient_id"].tolist()
    selected_pid = st.selectbox("Select patient ID", pid_list, index=0, key="case_pid")

    # Initialize session state for storing the last report
    if "case_report_text" not in st.session_state:
        st.session_state["case_report_text"] = ""

    default_prompt = (
        f"Generate a structured clinical case report for patient {int(selected_pid)} "
        f"with respect to risk of Clinically Definite Multiple Sclerosis (CDMS). "
        f"Use the NeuroRisk model prediction and SHAP explanations if helpful. "
        f"Include: (1) overall CDMS probability and risk level, "
        f"(2) key MRI / evoked potential findings that increase risk, "
        f"(3) protective or risk-reducing factors, and "
        f"(4) a brief interpretation suitable for a neurology clinic letter."
    )

    user_prompt = st.text_area(
        "Prompt sent to NeuroRisk Agent (you can edit it):",
        value=default_prompt,
        height=200,
    )

    if st.button("Generate Case Report", type="primary"):
        with st.spinner("NeuroRisk Agent is generating a case report..."):
            report = neuro_agent.run_neurorisk_agent(user_prompt)
        st.session_state["case_report_text"] = report

    if st.session_state["case_report_text"]:
        st.markdown("### Generated Case Report")
        st.markdown(st.session_state["case_report_text"])

        st.download_button(
            label="⬇️ Download case report as .txt",
            data=st.session_state["case_report_text"],
            file_name=f"patient_MS_{int(selected_pid):03d}_case_report.txt",
            mime="text/plain",
        )


# ===============================
# PAGE: COHORT & RISK RANKING
# ===============================
elif page == "Cohort & Risk Ranking":
    st.markdown("### 📊 Cohort Overview & Risk Ranking")

    k = st.slider(
        "Number of top-risk patients to display",
        min_value=5,
        max_value=50,
        value=10,
        step=5,
    )

    risk_df = ms_tools.rank_risk(k=k)

    proba_mean = cohort.get("proba_mean", None)
    proba_std = cohort.get("proba_std", None)

    col1, col2 = st.columns(2)
    with col1:
        metric_card(
            "Mean Predicted CDMS Risk",
            f"{proba_mean:.3f}" if proba_mean is not None else "N/A",
            "Across full cleaned dataset",
        )
    with col2:
        metric_card(
            "Risk Std. Deviation",
            f"{proba_std:.3f}" if proba_std is not None else "N/A",
            "Spread of predicted probabilities",
        )

    st.markdown("#### Top-Risk Patients")

    if risk_df.empty:
        st.info("No patients found for the current filters / cohort.")
    else:
        display_df = risk_df.copy()
        display_df["proba_cdms"] = (display_df["proba_cdms"] * 100).round(1)
        display_df = display_df.rename(
            columns={"proba_cdms": "CDMS Risk (%)"}
        )
        st.dataframe(display_df, use_container_width=True)

        # --- NEW: download risk ranking as CSV ---
        csv_risk = risk_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download risk ranking table (CSV)",
            data=csv_risk,
            file_name="top_risk_patients_ranking.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.markdown("#### Global Feature Importance (Logistic Regression Coefficients)")

    fig_coef = plot_global_coefficients(pipe, feature_cols, max_features=10)
    if fig_coef is not None:
        st.pyplot(fig_coef)
        st.markdown(
            """
            <div class="subtitle">
            Positive coefficients push the model toward CDMS (class 1), negative coefficients
            push toward Non-CDMS (class 2). This provides a global, model-level view of feature influence,
            complementary to local SHAP explanations.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Could not extract Logistic Regression coefficients from the pipeline.")

    st.markdown("---")
    st.markdown(
        """
        <div class="subtitle">
        This page highlights patients with the highest model-predicted CDMS probability and
        provides a global view of how features influence the Logistic Regression model.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===============================
# PAGE: WHAT-IF SIMULATION
# ===============================
elif page == "What-if Simulation":
    st.markdown("### 🧪 What-if Simulation (Counterfactual)")

    pid_list = patient_df["patient_id"].tolist()
    selected_pid = st.selectbox("Select patient ID", pid_list, index=0)

    df_all = df
    feature_cols_numeric = [c for c in df_all.columns if c not in ["group", "patient_id"]]
    num_cols = df_all[feature_cols_numeric].select_dtypes(include=[np.number]).columns.tolist()

    feature = st.selectbox("Select feature to modify", num_cols, index=0)

    row_idx = df_all[df_all["patient_id"] == selected_pid].index[0]
    orig_val = float(df_all.loc[row_idx, feature])

    new_val = st.slider(
        f"New value for {feature}",
        min_value=float(df_all[feature].min()),
        max_value=float(df_all[feature].max()),
        value=orig_val,
        step=1.0,
    )

    if st.button("Run What-if Simulation"):
        res = ms_tools.what_if(int(selected_pid), feature, new_val)

        col1, col2 = st.columns(2)
        with col1:
            metric_card(
                "Original CDMS Probability",
                f"{res['proba_orig']:.3f}",
                f"{feature} = {res['old_value']}",
            )
        with col2:
            metric_card(
                "New CDMS Probability",
                f"{res['proba_new']:.3f}",
                f"{feature} → {res['new_value']}",
            )

        delta = res["delta"]
        sign = "↑" if delta > 0 else "↓" if delta < 0 else "→"
        st.markdown(
            f"""
            <div class="card">
            <b>Δ Probability:</b> {sign} {delta:+.3f}<br>
            <div class="subtitle">
            This scenario shows how changing <b>{feature}</b> from {res['old_value']} to {res['new_value']}
            would affect the model’s estimated CDMS risk for this specific patient.
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Set a feature and click **Run What-if Simulation** to see the effect on risk.")


# ===============================
# PAGE: MODEL CARD
# ===============================
elif page == "Model Card":
    st.markdown("### 📄 Model Card – MS Logistic Regression Pipeline")

    st.markdown(
        f"""
        <div class="card">
        <h4>1. Model Overview</h4>
        <ul>
          <li><b>Type:</b> Logistic Regression (Scikit-learn Pipeline)</li>
          <li><b>Task:</b> Binary classification – CDMS (1) vs Non-CDMS (2)</li>
          <li><b>Dataset Size:</b> {cohort['n_patients']} patients after cleaning</li>
          <li><b>Features:</b> Demographics, breastfeeding, varicella, MRI / evoked potentials, etc.</li>
        </ul>

        <h4>2. Preprocessing</h4>
        <ul>
          <li>Missing values:
            <ul>
              <li><b>Schooling:</b> imputed with median</li>
              <li><b>Initial_Symptom:</b> imputed with mode</li>
              <li><b>Initial_EDSS, Final_EDSS:</b> dropped (&gt;50% missing)</li>
            </ul>
          </li>
          <li>Duplicates removed</li>
          <li>Outliers filtered with <b>Isolation Forest</b> (contamination = 0.05)</li>
          <li>Target mapping: 1 → CDMS, 2 → Non-CDMS (0)</li>
        </ul>

        <h4>3. Model Training</h4>
        <ul>
          <li>Train–test split: 70% train, 30% test (stratified)</li>
          <li>Balancing: SMOTE on training set only for experiments; final LR pipeline
              trained with/without SMOTE as evaluated</li>
          <li>Regularization and scaling encapsulated in the saved pipeline</li>
        </ul>

        <h4>4. Test Performance (Hold-out)</h4>
        <ul>
          <li><b>Accuracy:</b> 0.846</li>
          <li><b>Precision:</b> 0.853</li>
          <li><b>Recall (Sensitivity):</b> 0.806</li>
          <li><b>F1-score:</b> 0.829</li>
          <li><b>ROC–AUC:</b> 0.934</li>
        </ul>

        <h4>5. Explainability</h4>
        <ul>
          <li>Local explanations with <b>SHAP LinearExplainer</b></li>
          <li>Feature-level attributions visualised in the SHAP tab</li>
          <li>Global effect size overview via Logistic Regression coefficients in the Cohort tab</li>
        </ul>

        <h4>6. Intended Use</h4>
        <ul>
          <li>Research and educational purposes for exploring risk patterns in MS</li>
          <li>Not a replacement for clinical judgement</li>
          <li>Should not be used for standalone diagnosis or treatment decisions</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===============================
# PAGE: ABOUT
# ===============================
elif page == "About":
    st.markdown("### 📘 About NeuroRisk Agent")

    # --- Mission & Purpose ---
    st.markdown(
        """
        <div class="card">
        <h4>🎯 Mission & Purpose</h4>
        <p>
        <b>NeuroRisk Agent</b> is an explainable AI dashboard that estimates the risk of
        <b>Clinically Definite Multiple Sclerosis (CDMS)</b> from an early MS cohort, using a
        Logistic Regression pipeline enriched with SHAP explanations and an LLM assistant.
        </p>
        <p>
        The project aims to:
        </p>
        <ul>
          <li>📊 Provide transparent, feature-level explanations for CDMS risk</li>
          <li>🧠 Support data-driven discussion between clinicians and patients</li>
          <li>🎓 Serve as a research & teaching sandbox for MS prognosis modelling</li>
        </ul>
        <p>
        NeuroRisk Agent does <b>not</b> replace clinical judgement and is intended only for
        research and educational exploration.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Founder ---
    st.markdown("")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 3])
    with c1:
        try:
            st.image(ALI_IMG_PATH, width=140)
        except Exception:
            st.write("")
    with c2:
        st.markdown(
            """
            **🧬 Founder & Developer**  

            **👤 Name:** Ali Faiq Jari Alsaadawi  
            **🎓 Field:** Biomedical / Bioengineering (Bahçeşehir University, Istanbul)  
            **💼 Role:** Researcher, Developer & Clinical AI Enthusiast  
            **🧠 Focus:** AI-powered diagnostics, biomechanics, digital health tools  
            **📧 Contact:** [alifaiqjari@gmail.com](mailto:alifaiqjari@gmail.com)
            """
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # --- Supervisor (Co-Founder Spirit) ---
    st.markdown("")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    c3, c4 = st.columns([1, 3])
    with c3:
        try:
            st.image(SUPERVISOR_IMG_PATH, width=140)
        except Exception:
            st.write("")
    with c4:
        st.markdown(
            """
            **👨‍🏫 Scientific Mentor / Supervisor**  

            **Name:** Dr. Öğr. Üyesi Bora Büyüksaraç  
            **Institution:** Bahçeşehir University — Faculty of Engineering and Natural Sciences  
            **Department:** Biomedical Engineering  
            **📧 Contact:** [bora.buyuksarac@eng.bau.edu.tr](mailto:bora.buyuksarac@eng.bau.edu.tr)  

            **🔬 Research Focus:**  
            Medical Imaging • MRI • Perfusion Imaging • Image Processing • 3D Modelling
            """
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # --- Tech & Dataset ---
    st.markdown("")
    st.markdown(
        """
        <div class="card">
        <h4>🧩 Tech Stack & Dataset</h4>
        <p><b>Tech Stack:</b></p>
        <ul>
          <li>Python · Streamlit · Scikit-learn · SHAP · Pandas · NumPy</li>
          <li>Matplotlib for visual explanations</li>
          <li>Optional LLM layer via Google Gemini (NeuroRisk Agent)</li>
        </ul>
        <p><b>Dataset (high-level):</b></p>
        <ul>
          <li>Single-center cohort of patients with early MS / CIS</li>
          <li>Demographics, breastfeeding & varicella history</li>
          <li>MRI lesion patterns (periventricular, infratentorial, cortical, etc.)</li>
          <li>Evoked potentials (VEP, LL-SSEP) and CSF findings</li>
        </ul>
        <p>
        The dashboard is designed as a <b>research prototype</b> for thesis-level work and
        future publications on CDMS risk modelling and explainability.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
