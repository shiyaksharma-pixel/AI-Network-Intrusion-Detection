
import datetime

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="CyberShield | AI Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------
# CUSTOM CSS - CYBERSHIELD
# --------------------------------

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background:
        radial-gradient(ellipse at 50% 10%, #063b3a 0%, transparent 45%),
        linear-gradient(135deg, #020707, #061615 55%, #020909);
    color: #e8ffff;
}

/* REMOVE TOP HEADER */
header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #041514, #020909);
    border-right: 1px solid #07504d;
}

[data-testid="stSidebar"] * {
    color: #d9fafa !important;
}

/* SIDEBAR RADIO */
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent;
    border-radius: 9px;
    padding: 9px;
    transition: 0.3s;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #0b3432;
}

/* MAIN TITLE */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1px;
    margin-bottom: 5px;
    text-shadow: 0 0 20px #00d9cc55;
}

/* SUBTITLE */
.subtitle {
    color: #8abdb9;
    font-size: 14px;
    margin-bottom: 30px;
}

/* SECTION TITLE */
.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #eaffff;
    margin-top: 30px;
    margin-bottom: 18px;
}

/* METRIC CARDS */
.metric-card {
    background: linear-gradient(145deg, #0b2927, #041413);
    border: 1px solid #12615c;
    border-radius: 16px;
    padding: 23px;
    min-height: 130px;
    box-shadow: 0 5px 25px #00d9cc0c;
    transition: 0.3s ease;
}

.metric-card:hover {
    border-color: #00d9cc;
    box-shadow: 0 0 22px #00d9cc30;
    transform: translateY(-3px);
}

.metric-label {
    color: #91c5c0;
    font-size: 13px;
    margin-bottom: 12px;
    letter-spacing: 1px;
}

.metric-value {
    color: #ffffff;
    font-size: 31px;
    font-weight: 800;
}

.metric-icon {
    font-size: 23px;
}

/* INFORMATION CARDS */
.info-card {
    background: linear-gradient(145deg, #0b2624, #061514);
    border: 1px solid #15534f;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 18px;
    box-shadow: 0 5px 20px #00000040;
}

/* STATUS */
.status-online {
    color: #00e6c5;
    font-weight: 700;
}

/* BUTTONS */
div.stButton > button {
    background: linear-gradient(100deg, #00bdb2, #007e78);
    color: #ffffff;
    border: 1px solid #16e4d5;
    border-radius: 10px;
    padding: 11px 23px;
    font-weight: 700;
    transition: 0.3s ease;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #00e6d5, #00a69b);
    color: #001c1a;
    border: 1px solid #6ffff3;
    box-shadow: 0 0 18px #00e6d555;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: linear-gradient(145deg, #0b2624, #041211);
    border: 1px dashed #00a99e;
    border-radius: 14px;
    padding: 18px;
}

/* INPUTS */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #09201e;
    color: #ffffff;
    border-color: #17635d;
    border-radius: 9px;
}

/* HEADINGS */
h1, h2, h3, h4 {
    color: #f4ffff !important;
}

/* TEXT */
p, label, .stMarkdown {
    color: #c5e1df;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    border: 1px solid #15534f;
    border-radius: 12px;
    overflow: hidden;
}

/* METRICS */
[data-testid="stMetric"] {
    background: #08201e;
    border: 1px solid #15534f;
    border-radius: 12px;
    padding: 14px;
}

/* DIVIDERS */
hr {
    border-color: #15534f;
}

/* SCROLLBAR */
::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #020909;
}

::-webkit-scrollbar-thumb {
    background: #087d75;
    border-radius: 10px;
}


/* CYAN SIDEBAR NAVIGATION */
[data-testid="stSidebar"] input[type="radio"] {
    accent-color: #00e6d5 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #0b302d !important;
    border: 1px solid #00bdb2 !important;
    border-radius: 10px;
}

/* GLOWING METRIC NUMBERS */
.metric-value {
    color: #00e6d5 !important;
    text-shadow: 0 0 14px #00e6d555;
}

/* STREAMLIT METRIC NUMBERS */
[data-testid="stMetricValue"] {
    color: #00e6d5 !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# MODEL LOADING
# --------------------------------

MODEL_PATH = "models/best_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.markdown("# 🛡️ CyberShield")
    st.caption("AI-POWERED SECURITY PLATFORM")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Upload & Detect",
            "Detection Results",
            "About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")

    if os.path.exists(MODEL_PATH):
        st.markdown(
            '<p class="status-online">● Model Online</p>',
            unsafe_allow_html=True
        )
    else:
        st.error("Model Not Found")

    st.caption("AI Network Intrusion Detection")
    st.caption("CICIDS2017 Dataset")


# --------------------------------
# SESSION STATE
# --------------------------------

if "results" not in st.session_state:
    st.session_state.results = None

if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None

if "evaluation" not in st.session_state:
    st.session_state.evaluation = None

if "last_detection_time" not in st.session_state:
    st.session_state.last_detection_time = None

# --------------------------------
# REUSABLE METRIC CARD
# --------------------------------

def metric_card(icon, label, value, color="#60a5fa"):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">
            <span class="metric-icon">{icon}</span>
            &nbsp; {label}
        </div>
        <div class="metric-value" style="color:{color}">
            {value}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ================================================
# PAGE 1: DASHBOARD
# ================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Security Operations Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered network traffic analysis and intrusion detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="info-card">🟢 <b>Detection System Active</b>'
        '&nbsp;&nbsp; | &nbsp;&nbsp; CICIDS2017 Dataset Analysis'
        '&nbsp;&nbsp; | &nbsp;&nbsp; Machine Learning Pipeline Ready</div>',
        unsafe_allow_html=True
    )

    # Metrics

    if st.session_state.results is not None:

        results = st.session_state.results

        total = len(results)
        attacks = int((results["Traffic Status"] == "ATTACK").sum())
        benign = int((results["Traffic Status"] == "BENIGN").sum())

    else:
        total = 0
        attacks = 0
        benign = 0
    # Model Performance Overview

    evaluation = st.session_state.evaluation

    st.markdown(
        '<div class="section-title">Model Performance Overview</div>',
        unsafe_allow_html=True
    )

    if evaluation is not None:

        p1, p2, p3, p4 = st.columns(4)

        with p1:
            metric_card(
                "🎯", "ACCURACY",
                f"{evaluation['accuracy'] * 100:.2f}%"
            )

        with p2:
            metric_card(
                "📌", "PRECISION",
                f"{evaluation['precision'] * 100:.2f}%"
            )

        with p3:
            metric_card(
                "🔍", "RECALL",
                f"{evaluation['recall'] * 100:.2f}%"
            )

        with p4:
            metric_card(
                "⚖️", "F1 SCORE",
                f"{evaluation['f1'] * 100:.2f}%"
            )

    else:
        st.info("Run threat detection to view model performance.")
    st.markdown('<div class="section-title">Network Traffic Overview</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("📡", "TOTAL FLOWS ANALYZED", f"{total:,}")

    with c2:
        metric_card("🚨", "ATTACKS DETECTED", f"{attacks:,}", "#f87171")

    with c3:
        metric_card("🛡️", "BENIGN TRAFFIC", f"{benign:,}", "#4ade80")

    with c4:
        percentage = (attacks / total * 100) if total else 0
        metric_card("⚠️", "THREAT RATE", f"{percentage:.2f}%", "#fbbf24")

    # Analytics

    st.markdown('<div class="section-title">Threat Analytics</div>',
                unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:

        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Traffic Classification")

        if total > 0:

            chart_data = pd.DataFrame({
                "Traffic Type": ["BENIGN", "ATTACK"],
                "Flows": [benign, attacks]
            })

            st.bar_chart(
                chart_data.set_index("Traffic Type"),
                color="#3b82f6"
            )

        else:
            st.info("Upload a dataset and run detection to view analytics.")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:

        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Detection Summary")

        st.metric("Total Network Flows", f"{total:,}")
        st.metric("Threats Identified", f"{attacks:,}")
        st.metric("Safe Traffic", f"{benign:,}")

        if total > 0:
            st.progress(percentage / 100)
            st.caption(f"{percentage:.2f}% of analyzed traffic classified as attacks.")

        st.markdown("</div>", unsafe_allow_html=True)
    
    # --------------------------------
    # RECENT DETECTION ACTIVITY
    # --------------------------------

    st.markdown(
        '<div class="section-title">Recent Detection Activity</div>',
        unsafe_allow_html=True
    )

    if st.session_state.results is not None:

        recent_results = st.session_state.results

        recent_total = len(recent_results)

        recent_attacks = int(
            (recent_results["Traffic Status"] == "ATTACK").sum()
        )

        recent_benign = int(
            (recent_results["Traffic Status"] == "BENIGN").sum()
        )

        activity1, activity2 = st.columns(2)

        with activity1:
            st.markdown('<div class="info-card">', unsafe_allow_html=True)

            st.markdown("#### 📁 Dataset Information")

            st.write(
                "**Dataset Name:**",
                st.session_state.uploaded_name or "Unknown"
            )

            st.write(
                "**Last Detection:**",
                st.session_state.last_detection_time or "Not available"
            )

            st.write("**Detection Status:**")
            st.success("Completed Successfully")

            st.markdown("</div>", unsafe_allow_html=True)

        with activity2:
            st.markdown('<div class="info-card">', unsafe_allow_html=True)

            st.markdown("#### 📊 Latest Detection Summary")

            st.metric("Total Records", f"{recent_total:,}")
            st.metric("Attacks Detected", f"{recent_attacks:,}")
            st.metric("Benign Traffic", f"{recent_benign:,}")

            st.markdown("</div>", unsafe_allow_html=True)

    else:

        st.info(
            "No recent detection activity. "
            "Upload a dataset and run AI threat detection."
        )
    # Bottom section

    st.markdown('<div class="section-title">Detection System Information</div>',
                unsafe_allow_html=True)

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="info-card">
        <h4>🤖 AI Detection</h4>
        <p>Machine learning based network traffic classification.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
        <h4>📊 Dataset</h4>
        <p>CICIDS2017 network intrusion detection dataset.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="info-card">
        <h4>🔍 Classification</h4>
        <p>Traffic categorized as BENIGN or ATTACK.</p>
        </div>
        """, unsafe_allow_html=True)


# ================================================
# PAGE 2: UPLOAD & DETECT
# ================================================

elif page == "Upload & Detect":

    st.markdown(
        '<div class="main-title">Network Traffic Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a CICIDS2017 CSV file to scan and classify network traffic</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-title">Upload Dataset</div>',
                unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a CICIDS2017 CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            # Clean column names
            data.columns = data.columns.str.strip()

            # Remove duplicate columns
            data = data.loc[:, ~data.columns.duplicated()]

            st.success("Dataset uploaded successfully!")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Records", f"{len(data):,}")
            col2.metric("Total Features", f"{len(data.columns):,}")
            col3.metric("File Size", f"{uploaded_file.size / 1024:.1f} KB")

            st.markdown("### Dataset Preview")

            st.dataframe(
                data.head(10),
                use_container_width=True
            )

            st.markdown("---")

            if st.button("🚀 Run AI Threat Detection", use_container_width=True):

                if not os.path.exists(MODEL_PATH):
                    st.error("Model file not found. Check models/best_model.pkl")

                else:

                    try:

                        with st.spinner("Analyzing network traffic..."):

                            model = load_model()

                            # Remove actual label column if present
                            features = data.drop(
                                columns=["Label"],
                                errors="ignore"
                            )

                            # Match model's expected feature order
                            expected_features = model.feature_names_in_

                            features = features.reindex(
                                columns=expected_features
                            )

                            # Convert values to numeric
                            features = features.apply(
                                pd.to_numeric,
                                errors="coerce"
                            )

                            # Clean infinite values
                            features = features.replace(
                                [np.inf, -np.inf],
                                np.nan
                            )

                            # Predict
                            predictions = model.predict(features)


                            # ==========================================
                            # MODEL PERFORMANCE EVALUATION
                            # ==========================================


                            if "Label" in data.columns:

                                actual_labels = (
                                    data["Label"]
                                    .astype(str)
                                    .str.strip()
                                    .str.upper()
                                    .ne("BENIGN")
                                    .astype(int)
                                )

                                accuracy = accuracy_score(actual_labels, predictions)
                                precision = precision_score(
                                    actual_labels, predictions, zero_division=0
                                )
                                recall = recall_score(
                                    actual_labels, predictions, zero_division=0
                                )
                                f1 = f1_score(
                                    actual_labels, predictions, zero_division=0
                                )

                                cm = confusion_matrix(
                                    actual_labels, predictions, labels=[0, 1]
                                )

                                cm_df = pd.DataFrame(
                                    cm,
                                    index=["Actual BENIGN", "Actual ATTACK"],
                                    columns=["Predicted BENIGN", "Predicted ATTACK"]
                                )

                                report = classification_report(
                                    actual_labels,
                                    predictions,
                                    labels=[0, 1],
                                    target_names=["BENIGN", "ATTACK"],
                                    zero_division=0,
                                    output_dict=True
                                )

                                st.session_state.evaluation = {
                                    "accuracy": accuracy,
                                    "precision": precision,
                                    "recall": recall,
                                    "f1": f1,
                                    "confusion_matrix": cm_df,
                                    "report": pd.DataFrame(report).transpose()
                                }

                            # Build results
                            results = pd.DataFrame({
                                "Prediction": predictions,
                                "Traffic Status": [
                                    "BENIGN" if p == 0 else "ATTACK"
                                    for p in predictions
                                ]
                            })

                            # Preserve useful original columns
                            results.insert(
                                0,
                                "Record ID",
                                range(1, len(results) + 1)
                            )

                            st.session_state.results = results
                            st.session_state.uploaded_name = uploaded_file.name
                            st.session_state.last_detection_time = (
                                datetime.datetime.now().strftime("%d %b %Y, %I:%M:%S %p")
                            )

                        st.success("Threat detection completed successfully!")

                        st.rerun()

                    except Exception as e:

                        st.error(f"Prediction Error: {e}")

        except Exception as e:

            st.error(f"Unable to read dataset: {e}")

    else:

        st.info("Upload a CSV file to begin network traffic analysis.")

    st.markdown("---")

    st.markdown("### How Detection Works")

    st.write("1. Upload a CICIDS2017 network traffic CSV file.")
    st.write("2. The system extracts the required network features.")
    st.write("3. The trained machine learning pipeline analyzes each record.")
    st.write("4. Every record is classified as BENIGN or ATTACK.")


# ================================================
# PAGE 3: DETECTION RESULTS
# ================================================

elif page == "Detection Results":

    st.markdown(
        '<div class="main-title">Detection Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Review network traffic classification and detected threats</div>',
        unsafe_allow_html=True
    )

    if st.session_state.results is not None:

        results = st.session_state.results
        evaluation = st.session_state.evaluation

        if evaluation is not None:

            st.subheader("📊 Model Performance")

            m1, m2, m3, m4 = st.columns(4)

            m1.metric("Accuracy", f"{evaluation['accuracy'] * 100:.2f}%")
            m2.metric("Precision", f"{evaluation['precision'] * 100:.2f}%")
            m3.metric("Recall", f"{evaluation['recall'] * 100:.2f}%")
            m4.metric("F1 Score", f"{evaluation['f1'] * 100:.2f}%")

            st.markdown("#### Confusion Matrix")
            st.dataframe(
                evaluation["confusion_matrix"],
                use_container_width=True
            )

            st.markdown("#### Classification Report")
            st.dataframe(
                evaluation["report"],
                use_container_width=True
            )

        else:
            st.info("Performance evaluation is unavailable for this dataset.")

        total = len(results)
        attacks = int((results["Traffic Status"] == "ATTACK").sum())
        benign = int((results["Traffic Status"] == "BENIGN").sum())

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("📡", "TOTAL RECORDS", f"{total:,}")

        with c2:
            metric_card("🚨", "ATTACKS", f"{attacks:,}", "#f87171")

        with c3:
            metric_card("🛡️", "BENIGN", f"{benign:,}", "#4ade80")

        st.markdown('<div class="section-title">Classification Table</div>',
                    unsafe_allow_html=True)

        filter_option = st.selectbox(
            "Filter Results",
            ["All Traffic", "Only Attacks", "Only Benign"]
        )

        if filter_option == "Only Attacks":
            display_results = results[
                results["Traffic Status"] == "ATTACK"
            ]

        elif filter_option == "Only Benign":
            display_results = results[
                results["Traffic Status"] == "BENIGN"
            ]

        else:
            display_results = results

        st.dataframe(
            display_results.head(500),
            use_container_width=True
        )

        st.caption(f"Showing up to 500 of {len(display_results):,} matching records.")

        # Download report

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Complete Detection Report",
            data=csv,
            file_name="network_intrusion_detection_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        # Threat summary

        st.markdown('<div class="section-title">Threat Distribution</div>',
                    unsafe_allow_html=True)

        chart_data = pd.DataFrame({
            "Traffic Type": ["BENIGN", "ATTACK"],
            "Count": [benign, attacks]
        })

        st.bar_chart(
            chart_data.set_index("Traffic Type"),
            color="#3b82f6"
        )

    else:

        st.warning("No detection results available yet.")

        st.info("Go to Upload & Detect and upload a dataset to generate results.")


# ================================================
# PAGE 4: ABOUT PROJECT
# ================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About CyberShield</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-Based Network Intrusion Detection System</div>',
        unsafe_allow_html=True
    )

    # Project Overview
    st.markdown("""
    <div class="info-card">
        <h3>🛡️ Project Overview</h3>
        <p>
        CyberShield is an AI-powered Network Intrusion Detection System
        designed to identify potentially malicious network traffic
        using machine learning techniques.
        </p>
        <p>
        The system analyzes network traffic features and classifies
        each record into BENIGN or ATTACK categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Project Objectives
    st.markdown("### 🎯 Project Objectives")

    obj1, obj2 = st.columns(2)

    with obj1:
        st.markdown("""
        <div class="info-card">
            <h4>🔍 Threat Identification</h4>
            <p>Identify suspicious network traffic and potential cyberattacks.</p>
        </div>
        """, unsafe_allow_html=True)

    with obj2:
        st.markdown("""
        <div class="info-card">
            <h4>🤖 Automated Classification</h4>
            <p>Use machine learning to classify network traffic automatically.</p>
        </div>
        """, unsafe_allow_html=True)

    # System Workflow
    st.markdown("### ⚙️ System Workflow")

    st.markdown("""
    <div class="info-card">
        <p>📂 <b>Step 1:</b> Upload network traffic dataset (CSV).</p>
        <p>🔧 <b>Step 2:</b> Preprocess and extract required features.</p>
        <p>🤖 <b>Step 3:</b> Analyze traffic using the trained ML pipeline.</p>
        <p>🚨 <b>Step 4:</b> Classify records as BENIGN or ATTACK.</p>
        <p>📊 <b>Step 5:</b> Display detection results and model evaluation.</p>
    </div>
    """, unsafe_allow_html=True)

    # Dataset
    st.markdown("### 📚 Dataset")

    st.write(
        "The project uses the CICIDS2017 dataset, containing "
        "network traffic records representing benign activity "
        "and different types of cyberattacks."
    )

    # Machine Learning
    st.markdown("### 🧠 Machine Learning Model")

    st.write(
        "A trained machine learning pipeline is loaded from "
        "`models/best_model.pkl` to perform network traffic predictions."
    )

    st.write(
        "The system evaluates model performance using Accuracy, "
        "Precision, Recall, F1 Score and Confusion Matrix."
    )

    # Technology Stack
    st.markdown("### 💻 Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("""
        <div class="info-card">
            <h4>🐍 Python</h4>
            <p>Core programming language</p>
        </div>
        """, unsafe_allow_html=True)

    with tech2:
        st.markdown("""
        <div class="info-card">
            <h4>🌐 Streamlit</h4>
            <p>Interactive dashboard</p>
        </div>
        """, unsafe_allow_html=True)

    with tech3:
        st.markdown("""
        <div class="info-card">
            <h4>📊 Scikit-learn</h4>
            <p>Machine learning pipeline</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("Additional Libraries: Pandas, NumPy and Joblib.")

    # Detection Categories
    st.markdown("### 🚨 Detection Categories")

    col1, col2 = st.columns(2)

    with col1:
        st.success("🛡️ BENIGN - Normal network traffic")

    with col2:
        st.error("🚨 ATTACK - Potentially malicious traffic")

    # Project Team
    st.markdown("### 👩‍💻 Project Team")

    team1, team2 = st.columns(2)

    with team1:
        st.markdown("""
        <div class="info-card">
            <h4>👩 Kanak Wadhwa</h4>
            <p>Project Member</p>
        </div>
        """, unsafe_allow_html=True)

    with team2:
        st.markdown("""
        <div class="info-card">
            <h4>👩 Shiya Sharma</h4>
            <p>Project Member</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.caption(
        "CyberShield | AI-Based Network Intrusion Detection System"
    )
