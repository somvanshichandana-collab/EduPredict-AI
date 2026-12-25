
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================
# SESSION STATE
# =========================================

if "history" not in st.session_state:
    st.session_state.history = []

# =========================================
# PROFESSIONAL CSS
# =========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
    border-right: 1px solid #263750;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

.hero {
    background: linear-gradient(120deg,#14243e,#087e8b);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #286078;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
}

.hero p {
    color: #c5e8ee;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: #162338;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #293d57;
}

div[data-testid="stMetricLabel"] {
    color: #9db2c9;
}

div[data-testid="stMetricValue"] {
    color: #35d6c2;
}

.stButton > button {
    background: linear-gradient(90deg,#087e8b,#13b8a6);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    min-height: 42px;
}

.stButton > button:hover {
    background: #087e8b;
    color: white;
}

.stDownloadButton > button {
    background: #173c52;
    color: #65e4d5;
    border: 1px solid #248b91;
    border-radius: 10px;
}

h1, h2, h3 {
    color: #f8fafc;
}

hr {
    border-color: #293b54;
}

.footer {
    text-align: center;
    color: #8497ad;
    padding: 25px;
    border-top: 1px solid #263750;
    margin-top: 35px;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="hero">
    <h1>🎓 EduPredict AI</h1>
    <p>Intelligent Student Performance Analytics Platform</p>
    <p>Empowering Better Academic Decisions Through AI</p>
</div>
""", unsafe_allow_html=True)

# =========================================
# SIDEBAR
# =========================================

st.sidebar.markdown("# 🎓 EduPredict AI")
st.sidebar.caption("ACADEMIC ANALYTICS PLATFORM")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Analytics",
        "AI Prediction",
        "Bulk Prediction",
        "Dataset",
        "Reports"
    ]
)

st.sidebar.divider()
st.sidebar.caption("ML Model: Decision Tree")
st.sidebar.caption("Version: 2.0")

# =========================================
# SAMPLE DATASET
# =========================================

sample_data = pd.DataFrame({
    "hours": [1, 2, 3, 4, 5, 6, 7, 8, 3, 6, 5, 9],
    "attendance": [40, 50, 55, 65, 70, 80, 90, 95, 60, 85, 75, 98],
    "marks": [30, 35, 45, 50, 60, 70, 85, 95, 42, 78, 65, 98]
})

# =========================================
# CSV UPLOAD
# =========================================

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

data = sample_data.copy()

if uploaded_file is not None:

    try:
        raw_data = pd.read_csv(uploaded_file)

        required_columns = [
            "hours",
            "attendance",
            "marks"
        ]

        if all(col in raw_data.columns for col in required_columns):

            data = raw_data[required_columns].apply(
                pd.to_numeric,
                errors="coerce"
            ).dropna()

            data = data[
                (data["hours"] >= 0) &
                (data["hours"] <= 24) &
                (data["attendance"] >= 0) &
                (data["attendance"] <= 100) &
                (data["marks"] >= 0) &
                (data["marks"] <= 100)
            ].reset_index(drop=True)

            if len(data) < 5 or data["marks"].nunique() < 2:
                st.sidebar.error("Need at least 5 valid records with different marks.")
                data = sample_data.copy()
            else:
                st.sidebar.success("Dataset uploaded successfully!")

        else:
            st.sidebar.error(
                "CSV needs hours, attendance, marks columns."
            )

    except Exception:
        st.sidebar.error("Invalid CSV file.")

# =========================================
# MODEL TRAINING
# =========================================

if len(data) < 5 or data["marks"].nunique() < 2:
    st.error("Dataset must contain at least 5 valid records and different marks.")
    st.stop()

X = data[["hours", "attendance"]]
y = data["marks"]

model = DecisionTreeRegressor(
    max_depth=4,
    random_state=42
)

model.fit(X, y)

# Independent evaluation
mae = None
r2 = None

if len(data) >= 10:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    evaluation_model = DecisionTreeRegressor(
        max_depth=4,
        random_state=42
    )

    evaluation_model.fit(X_train, y_train)

    predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

# =========================================
# PERFORMANCE CATEGORY
# =========================================

def get_category(marks):

    if marks >= 75:
        return "Excellent"

    elif marks >= 50:
        return "Average"

    return "Needs Improvement"

# =========================================
# OVERVIEW
# =========================================

if page == "Overview":

    st.header("📊 Dashboard Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("👥 Total Students", len(data))
    c2.metric("📈 Average Marks", f"{data['marks'].mean():.1f}")
    c3.metric("📅 Attendance", f"{data['attendance'].mean():.1f}%")
    c4.metric("📚 Study Hours", f"{data['hours'].mean():.1f} hrs")

    st.divider()

    st.subheader("🏆 Performance Distribution")

    excellent = int((data["marks"] >= 75).sum())
    average = int(((data["marks"] >= 50) & (data["marks"] < 75)).sum())
    improvement = int((data["marks"] < 50).sum())

    a, b, c = st.columns(3)

    a.metric("Excellent", excellent)
    b.metric("Average", average)
    c.metric("Needs Improvement", improvement)

    st.subheader("📋 Recent Records")

    st.dataframe(
        data.tail(5),
        use_container_width=True,
        hide_index=True
    )

# =========================================
# ANALYTICS
# =========================================

elif page == "Analytics":

    st.header("📈 Academic Analytics")

    st.subheader("Study Hours vs Marks")

    st.scatter_chart(
        data,
        x="hours",
        y="marks"
    )

    st.subheader("Attendance vs Marks")

    st.scatter_chart(
        data,
        x="attendance",
        y="marks"
    )

    st.subheader("Marks Distribution")

    st.bar_chart(
        data["marks"]
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        data.describe().round(2),
        use_container_width=True
    )

# =========================================
# AI PREDICTION
# =========================================

elif page == "AI Prediction":

    st.header("🤖 AI Performance Prediction")

    st.write(
        "Enter study hours and attendance to estimate academic marks."
    )

    col1, col2 = st.columns(2)

    with col1:
        hours = st.slider(
            "📚 Daily Study Hours",
            0.0, 12.0, 5.0, 0.5
        )

    with col2:
        attendance = st.slider(
            "📅 Attendance Percentage",
            0, 100, 75
        )

    if st.button("🚀 Predict Performance"):

        input_data = pd.DataFrame({
            "hours": [hours],
            "attendance": [attendance]
        })

        result = float(model.predict(input_data)[0])
        result = max(0, min(100, result))

        result_category = get_category(result)

        st.divider()

        st.metric(
            "🎯 Predicted Marks",
            f"{result:.2f} / 100"
        )

        st.progress(int(result))

        st.success(
            f"Performance Category: {result_category}"
        )

        st.info(
            "This is an estimate from the trained dataset, "
            "not a guaranteed exam result."
        )

        st.session_state.history.append({
            "hours": hours,
            "attendance": attendance,
            "predicted_marks": round(result, 2),
            "category": result_category
        })

# =========================================
# BULK PREDICTION
# =========================================

elif page == "Bulk Prediction":

    st.header("📂 Bulk Student Prediction")

    bulk = data.copy()

    bulk["predicted_marks"] = model.predict(
        bulk[["hours", "attendance"]]
    ).round(2)

    bulk["predicted_marks"] = bulk["predicted_marks"].clip(0, 100)

    bulk["category"] = bulk["predicted_marks"].apply(
        get_category
    )

    st.metric("Total Records Processed", len(bulk))

    st.dataframe(
        bulk,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Bulk Report",
        data=bulk.to_csv(index=False).encode("utf-8"),
        file_name="EduPredict_Bulk_Report.csv",
        mime="text/csv"
    )

# =========================================
# DATASET MANAGEMENT
# =========================================

elif page == "Dataset":

    st.header("🗂️ Dataset Management")

    c1, c2, c3 = st.columns(3)

    c1.metric("Valid Records", len(data))
    c2.metric("Total Features", 2)
    c3.metric("Target Column", "Marks")

    st.subheader("Dataset Preview")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Column Information")

    st.write("📚 hours - Daily study hours")
    st.write("📅 attendance - Attendance percentage")
    st.write("🎯 marks - Actual student marks")

    st.download_button(
        "📥 Download Dataset",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="EduPredict_Dataset.csv",
        mime="text/csv"
    )

# =========================================
# REPORTS
# =========================================

elif page == "Reports":

    st.header("📑 Reports & Model Evaluation")

    st.subheader("Model Information")

    st.write("Algorithm: Decision Tree Regressor")
    st.write("Input: Study Hours and Attendance")
    st.write("Output: Predicted Marks")

    if mae is not None:

        a, b = st.columns(2)

        a.metric("Test MAE", f"{mae:.2f}")
        b.metric("Test R² Score", f"{r2:.2f}")

    else:

        st.info(
            "At least 10 valid records are required for train/test evaluation."
        )

    st.divider()

    st.subheader("Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Download History CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="EduPredict_History.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

    else:

        st.info("No prediction history available.")

# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("""
<div class="footer">
    <h3>🎓 EduPredict AI</h3>
    Intelligent Student Performance Analytics Platform<br>
    Python | Streamlit | Pandas | Scikit-learn<br>
    © 2026 EduPredict AI
</div>
""", unsafe_allow_html=True)
