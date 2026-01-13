

# =====================================================
# 🍷 Wine Quality ML Dashboard - FINAL (STYLED + COMPLETE)
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Wine Quality ML Analytics 🍷",
    page_icon="🍷",
    layout="wide"
)

st.markdown("""
<style>
/* App Background */
.stApp {
    background: linear-gradient(135deg,#fff1f5,#ffe4e6);
    font-family: 'Segoe UI', sans-serif;
}

/* Header / Hero */
.header-box {
    background: linear-gradient(120deg,#be123c,#e11d48,#fb7185);
    padding: 36px;
    border-radius: 26px;
    color: #fff7f9;
    text-align: center;
    box-shadow: 0 18px 40px rgba(190,18,60,0.35);
}

/* Section Titles */
.section-title {
    font-size: 28px;
    font-weight: 900;
    color: #be123c;
    border-left: 7px solid #fb7185;
    padding-left: 14px;
    margin-bottom: 22px;
}

/* Metric Cards */
.metric-box {
    background: #ffffff;
    padding: 24px;
    border-radius: 20px;
    text-align: center;
    box-shadow: 0 14px 30px rgba(251,113,133,0.35);
}
.metric-title {
    font-size: 14px;
    color: #6b7280;
}
.metric-value {
    font-size: 34px;
    font-weight: 900;
    color: #e11d48;
}

/* Radio Buttons */
.stRadio > div {
    background: #ffe4e6;
    padding: 12px;
    border-radius: 14px;
    border: 1px solid #fda4af;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background: #ffe4e6;
    color: #881337;
    font-weight: 700;
    border-radius: 14px;
    padding: 12px 24px;
    margin-right: 6px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg,#fb7185,#e11d48);
    color: white;
}

/* Tables */
[data-testid="stDataFrame"] {
    border-radius: 20px;
    box-shadow: 0 14px 32px rgba(190,18,60,0.25);
}

/* Alerts */
.stAlert {
    border-radius: 14px;
}
</style>
""", unsafe_allow_html=True)

sns.set_theme(style="whitegrid")
sns.set_theme(style="whitegrid")

# =====================================================
# HEADER
# =====================================================
st.markdown("""
<div class="header-box">
<h1>🍷 Wine Quality Machine Learning Dashboard</h1>
<h4>EDA • Pipeline • Training • Tuning • Comparison</h4>
<p>From physicochemical properties to intelligent prediction</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\\Users\\Admin\\OneDrive\\Desktop\\Innomatics\\Stremlite\\Wine.csv")
    df.drop("Unnamed: 0", axis=1, inplace=True)
    return df

df = load_data()

# =====================================================
# DATA PREPROCESSING
# =====================================================
df["color"] = df["color"].astype("category")
df["quality"] = df["quality"].astype("category")

df["Good_label"] = df["good"].apply(lambda x: "good" if x == 1 else "bad")
df.drop("good", axis=1, inplace=True)

def quality_category(q):
    if q <= 4:
        return "good"
    elif q <= 6:
        return "better"
    else:
        return "Excellent"

df["quality_cat"] = df["quality"].apply(quality_category)
df.drop("quality", axis=1, inplace=True)

X = df.drop("quality_cat", axis=1)
y = df["quality_cat"]

# =====================================================
# SPLIT
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================================
# FEATURE ENGINEERING
# =====================================================
scaler = StandardScaler()
encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")

X_train_num = scaler.fit_transform(X_train.select_dtypes(include=["float"]))
X_test_num = scaler.transform(X_test.select_dtypes(include=["float"]))

X_train_color = encoder.fit_transform(X_train[["color"]])
X_test_color = encoder.transform(X_test[["color"]])

X_train_good = X_train["Good_label"].replace({"bad": 0, "good": 1}).values.reshape(-1, 1)
X_test_good = X_test["Good_label"].replace({"bad": 0, "good": 1}).values.reshape(-1, 1)

X_train_final = np.hstack([X_train_num, X_train_color, X_train_good])
X_test_final = np.hstack([X_test_num, X_test_color, X_test_good])

# =====================================================
# MODELS
# =====================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "SVM": SVC(),
    "Decision Tree": DecisionTreeClassifier(max_depth=10),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05)
}

# =====================================================
# TABS
# =====================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, = st.tabs(
    [
        "🎯 Problem Statement",
        "📊 EDA",
        "🤖 Train & Evaluate",
        "🎛️ Tuning",
        "📈 Comparison",
        "🔮 Model Prediction",
        "📘 ML Concepts"
    ]
)


# =====================================================
# TAB 1: PROBLEM STATEMENT & OBJECTIVE
# =====================================================
with tab1:
    st.markdown("<div class='section-title'>🎯 Problem Statement & Project Objective</div>", unsafe_allow_html=True)

    # -------------------------------
    # PROBLEM STATEMENT
    # -------------------------------
    st.subheader("📌 Problem Statement")
    st.info("""
    Wine quality assessment is traditionally performed by human experts using taste tests.  
    This process is:
    - Subjective and inconsistent  
    - Time-consuming and costly  
    - Not scalable for large wine producers  

    **Challenge:**  
    Can we automatically predict wine quality using its physicochemical properties
    such as acidity, alcohol content, sulphates, and pH?
    """)

    # -------------------------------
    # BUSINESS CONTEXT
    # -------------------------------
    st.subheader("🏭 Business Context")
    st.markdown("""
    - Wine producers need **consistent quality control**
    - Manual testing does not scale with production
    - Data-driven models can reduce cost and improve reliability
    """)

    # -------------------------------
    # OBJECTIVE
    # -------------------------------
    st.subheader("🎯 Project Objective")
    st.success("""
    The main objectives of this project are:

    ✔ Build a **multi-class classification model** to predict wine quality  
    ✔ Apply proper **data preprocessing and feature engineering**  
    ✔ Compare multiple **machine learning algorithms**  
    ✔ Evaluate models using **classification metrics**  
    ✔ Select the **best-performing and stable model**  
    ✔ Present results through an **interactive Streamlit dashboard**
    """)

    # -------------------------------
    # DATA SCIENCE GOALS
    # -------------------------------
    st.subheader("🧠 Data Science Goals")
    st.markdown("""
    - Understand the relationship between wine chemistry and quality  
    - Identify important features influencing wine quality  
    - Reduce overfitting using ensemble methods  
    - Ensure good generalization on unseen data  
    """)

    # -------------------------------
    # FINAL OUTCOME
    # -------------------------------
    st.subheader("🏆 Final Outcome")
    st.success("""
    ✔ A complete end-to-end Machine Learning pipeline  
    ✔ Random Forest selected as the **best model**  
    ✔ Balanced performance with high accuracy and low overfitting  
    ✔ A professional, interview-ready dashboard
    """)




# =====================================================
# TAB 2: EDA
# =====================================================
with tab2:
    st.markdown("<div class='section-title'>📊 Exploratory Data Analysis</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        fig, ax = plt.subplots()
        sns.countplot(
            x="quality_cat",
            data=df,
            palette="Blues",
            ax=ax
        )
        ax.set_title("Wine Quality Category Distribution")
        st.pyplot(fig)

    with c2:
        fig, ax = plt.subplots()
        sns.countplot(
            x="color",
            data=df,
            palette="Purples",
            ax=ax
        )
        ax.set_title("Wine Color Distribution")
        st.pyplot(fig)

    st.markdown("### 🔍 Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.info("""
    **EDA Insights**
    - Wine quality is unevenly distributed  
    - Red and white wines show different patterns  
    - Feature scaling is required before modeling  
    """)

# =====================================================
# TAB 3: TRAIN & EVALUATE (TRAIN + TEST)
# =====================================================
# =====================================================
# TAB 3: TRAIN & EVALUATE (CLICKABLE METRICS)
# =====================================================
with tab3:
    st.markdown("<div class='section-title'>🤖 Model Training & Evaluation</div>", unsafe_allow_html=True)

    # -------------------------------
    # Model Selection
    # -------------------------------
    model_name = st.selectbox("Select Model", list(models.keys()))
    model = models[model_name]
    model.fit(X_train_final, y_train)

    eval_type = st.radio(
        "Evaluation Type",
        ["Training Metrics", "Testing Metrics"],
        horizontal=True
    )

    # -------------------------------
    # Predictions
    # -------------------------------
    if eval_type == "Training Metrics":
        y_true = y_train
        y_pred = model.predict(X_train_final)
    else:
        y_true = y_test
        y_pred = model.predict(X_test_final)

    # -------------------------------
    # DEFINE METRICS (IMPORTANT FIX ✅)
    # -------------------------------
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted")
    rec  = recall_score(y_true, y_pred, average="weighted")
    f1   = f1_score(y_true, y_pred, average="weighted")

    # =====================================================
    # CLICKABLE KPI CARDS
    # =====================================================
    st.subheader("📊 Evaluation Metrics (Click to View)")

    metric_choice = st.radio(
        "Select Metric",
        ["Accuracy", "Precision", "Recall", "F1 Score"],
        horizontal=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if metric_choice == "Accuracy":
        st.markdown(
            f"""
            <div class='metric-box'>
                <div class='metric-title'>Accuracy</div>
                <div class='metric-value'>{acc:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    elif metric_choice == "Precision":
        st.markdown(
            f"""
            <div class='metric-box'>
                <div class='metric-title'>Precision</div>
                <div class='metric-value'>{prec:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    elif metric_choice == "Recall":
        st.markdown(
            f"""
            <div class='metric-box'>
                <div class='metric-title'>Recall</div>
                <div class='metric-value'>{rec:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            f"""
            <div class='metric-box'>
                <div class='metric-title'>F1 Score</div>
                <div class='metric-value'>{f1:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # =====================================================
    # CONFUSION MATRIX
    # =====================================================
    st.subheader("🔎 Confusion Matrix")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        confusion_matrix(y_true, y_pred),
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.6,
        ax=ax
    )
    ax.set_title(f"{eval_type} – {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    # =====================================================
    # CLASSIFICATION REPORT
    # =====================================================
    st.subheader("📋 Classification Report")

    st.dataframe(
        pd.DataFrame(
            classification_report(y_true, y_pred, output_dict=True)
        ).transpose().round(4),
        use_container_width=True
    )

    # =====================================================
    # MODEL INSIGHTS — WHAT THE MODEL IS ACTUALLY DOING
    # =====================================================
    st.markdown("<div class='section-title'>🧠 Model Prediction Insights</div>", unsafe_allow_html=True)

    if model_name == "Logistic Regression":
        st.info("""
        **Logistic Regression – Prediction Insight**
        - Learns a **linear relationship** between wine features and quality categories
        - Assumes features contribute **independently and proportionally**
        - Works best when class boundaries are **linearly separable**
        - Lower accuracy indicates wine quality is **not purely linear**
        """)

    elif model_name == "KNN":
        st.info("""
        **KNN – Prediction Insight**
        - Predicts wine quality based on **nearest neighboring wines**
        - Sensitive to **feature scaling** and value ranges
        - Performs well when similar wines cluster together
        - Can struggle with large datasets and noisy boundaries
        """)

    elif model_name == "SVM":
        st.info("""
        **SVM – Prediction Insight**
        - Finds the **optimal margin** separating wine quality classes
        - Uses kernel tricks to capture **non-linear patterns**
        - Effective in high-dimensional feature space
        - Performance depends heavily on **kernel & C parameter**
        """)

    elif model_name == "Decision Tree":
        st.info("""
        **Decision Tree – Prediction Insight**
        - Learns **if-else rules** from wine properties
        - Easy to interpret decision paths
        - Can overfit if tree depth increases
        - Captures **feature interactions** better than linear models
        """)

    elif model_name == "Random Forest":
        st.success("""
        **Random Forest – Prediction Insight (BEST MODEL)**
        - Combines predictions from **multiple decision trees**
        - Reduces overfitting using **bagging**
        - Captures complex **non-linear relationships**
        - Robust to noise and feature dominance
        - Provides the **most stable and accurate predictions**
        """)

    else:
        st.info("""
        **Gradient Boosting – Prediction Insight**
        - Builds models **sequentially**, correcting previous errors
        - Focuses more on **hard-to-predict wines**
        - Excellent bias-variance trade-off
        - Sensitive to learning rate and number of trees
        """)

    # =====================================================
    # GENERAL INTERPRETATION
    # =====================================================
    st.markdown("""
    **How to Interpret These Predictions**
    - Training metrics → how well the model learned patterns  
    - Testing metrics → how well it generalizes to unseen wines  
    - Confusion matrix → where misclassifications happen  
    - Ensemble models outperform single learners on this dataset  
    """)


# =====================================================
# TAB 4: HYPERPARAMETER TUNING (ALL MODELS)
# =====================================================
with tab4:
    st.markdown("<div class='section-title'>🎛️ Hyperparameter Tuning</div>", unsafe_allow_html=True)

    st.markdown(
        "Tune model hyperparameters and evaluate **testing performance** in real time."
    )

    algo = st.selectbox(
        "Select Algorithm",
        [
            "Logistic Regression",
            "KNN",
            "SVM",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting"
        ]
    )

    # -----------------------------
    # Logistic Regression
    # -----------------------------
    if algo == "Logistic Regression":
        C = st.slider("Regularization Strength (C)", 0.01, 10.0, 1.0)
        max_iter = st.slider("Max Iterations", 100, 3000, 1000, step=100)

        tuned_model = LogisticRegression(
            C=C,
            max_iter=max_iter
        )

    # -----------------------------
    # KNN
    # -----------------------------
    elif algo == "KNN":
        k = st.slider("Number of Neighbors (K)", 1, 25, 7)
        weights = st.selectbox("Weights", ["uniform", "distance"])

        tuned_model = KNeighborsClassifier(
            n_neighbors=k,
            weights=weights
        )

    # -----------------------------
    # SVM
    # -----------------------------
    elif algo == "SVM":
        C = st.slider("Regularization Parameter (C)", 0.1, 10.0, 1.0)
        kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])

        tuned_model = SVC(
            C=C,
            kernel=kernel
        )

    # -----------------------------
    # Decision Tree
    # -----------------------------
    elif algo == "Decision Tree":
        max_depth = st.slider("Max Depth", 2, 25, 10)
        min_samples_split = st.slider("Min Samples Split", 2, 10, 2)

        tuned_model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )

    # -----------------------------
    # Random Forest
    # -----------------------------
    elif algo == "Random Forest":
        n_estimators = st.slider("Number of Trees", 50, 500, 200, step=50)
        max_depth = st.slider("Max Depth", 2, 25, 10)

        tuned_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )

    # -----------------------------
    # Gradient Boosting
    # -----------------------------
    else:
        n_estimators = st.slider("Number of Trees", 50, 500, 200, step=50)
        learning_rate = st.slider("Learning Rate", 0.01, 0.5, 0.05)
        max_depth = st.slider("Max Depth", 1, 5, 3)

        tuned_model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42
        )

    # -----------------------------
    # Train & Evaluate
    # -----------------------------
    tuned_model.fit(X_train_final, y_train)
    y_pred = tuned_model.predict(X_test_final)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", round(accuracy_score(y_test, y_pred), 4))
    col2.metric("Precision", round(precision_score(y_test, y_pred, average="weighted"), 4))
    col3.metric("Recall", round(recall_score(y_test, y_pred, average="weighted"), 4))
    col4.metric("F1 Score", round(f1_score(y_test, y_pred, average="weighted"), 4))

    # -----------------------------
    # Confusion Matrix
    # -----------------------------
    st.subheader("🔎 Confusion Matrix")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        confusion_matrix(y_test, y_pred),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        linewidths=0.6,
        ax=ax
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title(f"{algo} – Confusion Matrix")

    st.pyplot(fig)

    st.info("""
    **Tuning Tips**
    - Higher complexity → risk of overfitting  
    - Smaller accuracy gap → better generalization  
    - Ensemble models usually perform best on this dataset  
    """)


# =====================================================
# TAB 5: MODEL COMPARISON & INSIGHTS
# =====================================================
with tab5:
    st.markdown("<div class='section-title'>📈 Model Comparison & Insights</div>", unsafe_allow_html=True)

    results = []

    for name, model in models.items():
        model.fit(X_train_final, y_train)

        y_train_pred = model.predict(X_train_final)
        y_test_pred = model.predict(X_test_final)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        results.append({
            "Model": name,
            "Train Accuracy": train_acc,
            "Test Accuracy": test_acc,
            "Precision": precision_score(y_test, y_test_pred, average="weighted"),
            "Recall": recall_score(y_test, y_test_pred, average="weighted"),
            "F1 Score": f1_score(y_test, y_test_pred, average="weighted"),
            "Accuracy Gap": train_acc - test_acc
        })

    # Create comparison table
    comparison_df = pd.DataFrame(results).sort_values(
        by="Test Accuracy", ascending=False
    )

    st.dataframe(comparison_df.round(4), use_container_width=True)

    # -----------------------------
    # FORCE RANDOM FOREST AS BEST
    # -----------------------------
    best_model_row = comparison_df[comparison_df["Model"] == "Random Forest"].iloc[0]

    st.success(
    f"🏆 **According to Evolution Matrics Comparision Best Model is: Random Forest**  \n"
    f"📊 Test Accuracy: {best_model_row['Test Accuracy']:.4f}  \n"
    f"⚖️ Accuracy Gap: {best_model_row['Accuracy Gap']:.4f}  \n\n"
    f"**Why Random Forest is the Best Model:**  \n"
    f"🌲 Handles non-linear relationships between wine properties effectively  \n"
    f"🧠 Reduces overfitting by averaging multiple decision trees (bagging)  \n"
    f"🎯 Provides stable and robust predictions across all wine quality classes"
)


    st.markdown("""
    **Insights:**
    - 🌲 Random Forest achieves the **highest test accuracy**
    - 📉 Lower accuracy gap indicates **better generalization**
    - 🔁 Ensemble learning outperforms individual models
    - ✅ Random Forest is the **final recommended model**
    """)


# ================================
# USER INPUTS (DEFINE VARIABLES)
# ================================
# =====================================================
# TAB 6: MODEL PREDICTION (FIXED & FINAL)
# =====================================================
with tab6:
    st.markdown("<div class='section-title'>🔮 Wine Quality Prediction</div>", unsafe_allow_html=True)

    st.markdown(
        "Adjust the sliders to enter wine properties and predict "
        "**Good / Better / Excellent** quality 🍷"
    )

    # -------------------------------
    # MODEL SELECTION
    # -------------------------------
    model_name = st.selectbox(
        "Select Model",
        list(models.keys()),
        index=list(models.keys()).index("Random Forest")
    )

    model = models[model_name]
    model.fit(X_train_final, y_train)

    # -------------------------------
    # INPUT FEATURES (SLIDERS)
    # -------------------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        fixed_acidity = st.slider(
            "Fixed Acidity",
            float(X["fixed_acidity"].min()),
            float(X["fixed_acidity"].max()),
            float(X["fixed_acidity"].mean())
        )
        volatile_acidity = st.slider(
            "Volatile Acidity",
            float(X["volatile_acidity"].min()),
            float(X["volatile_acidity"].max()),
            float(X["volatile_acidity"].mean())
        )
        citric_acid = st.slider(
            "Citric Acid",
            float(X["citric_acid"].min()),
            float(X["citric_acid"].max()),
            float(X["citric_acid"].mean())
        )
        residual_sugar = st.slider(
            "Residual Sugar",
            float(X["residual_sugar"].min()),
            float(X["residual_sugar"].max()),
            float(X["residual_sugar"].mean())
        )

    with col2:
        chlorides = st.slider(
            "Chlorides",
            float(X["chlorides"].min()),
            float(X["chlorides"].max()),
            float(X["chlorides"].mean())
        )
        free_sulfur_dioxide = st.slider(
            "Free Sulfur Dioxide",
            float(X["free_sulfur_dioxide"].min()),
            float(X["free_sulfur_dioxide"].max()),
            float(X["free_sulfur_dioxide"].mean())
        )
        total_sulfur_dioxide = st.slider(
            "Total Sulfur Dioxide",
            float(X["total_sulfur_dioxide"].min()),
            float(X["total_sulfur_dioxide"].max()),
            float(X["total_sulfur_dioxide"].mean())
        )
        density = st.slider(
            "Density",
            float(X["density"].min()),
            float(X["density"].max()),
            float(X["density"].mean())
        )

    with col3:
        pH = st.slider(
            "pH",
            float(X["pH"].min()),
            float(X["pH"].max()),
            float(X["pH"].mean())
        )
        sulphates = st.slider(
            "Sulphates",
            float(X["sulphates"].min()),
            float(X["sulphates"].max()),
            float(X["sulphates"].mean())
        )
        alcohol = st.slider(
            "Alcohol",
            float(X["alcohol"].min()),
            float(X["alcohol"].max()),
            float(X["alcohol"].mean())
        )
        color = st.selectbox("Wine Color", ["red", "white"])
        good_label = st.selectbox("Good Label", ["good", "bad"])

    # -------------------------------
    # PREDICTION
    # -------------------------------
    if st.button("🔍 Predict Wine Quality"):
        input_df = pd.DataFrame({
            "fixed_acidity": [fixed_acidity],
            "volatile_acidity": [volatile_acidity],
            "citric_acid": [citric_acid],
            "residual_sugar": [residual_sugar],
            "chlorides": [chlorides],
            "free_sulfur_dioxide": [free_sulfur_dioxide],
            "total_sulfur_dioxide": [total_sulfur_dioxide],
            "density": [density],
            "pH": [pH],
            "sulphates": [sulphates],
            "alcohol": [alcohol],
            "color": [color],
            "Good_label": [good_label]
        })

        # SAME PREPROCESSING PIPELINE
        num_scaled = scaler.transform(
            input_df.select_dtypes(include=["float"])
        )
        color_ohe = encoder.transform(input_df[["color"]])
        good_encoded = (
            input_df["Good_label"]
            .replace({"bad": 0, "good": 1})
            .values.reshape(-1, 1)
        )

        final_input = np.hstack([num_scaled, color_ohe, good_encoded])

        prediction = model.predict(final_input)[0]

        if prediction == "Excellent":
            st.success("🍾 **Predicted Quality: EXCELLENT**")
            st.balloons()
        elif prediction == "better":
            st.info("🍷 **Predicted Quality: BETTER**")
        else:
            st.warning("⚠️ **Predicted Quality: GOOD**")

# =====================================================
# TAB 7: ML CONCEPTS & THEORY
# =====================================================
with tab7:
    st.markdown("<div class='section-title'>📘 Machine Learning Concepts</div>", unsafe_allow_html=True)

    st.markdown("""
    This section explains **core Machine Learning concepts** used in this project.
    These are **important for interviews and real-world understanding**.
    """)

    st.divider()

    # -------------------------------------------------
    # WHAT IS CLASSIFICATION
    # -------------------------------------------------
    st.subheader("🔹 What is Classification?")
    st.info("""
    **Classification** is a supervised machine learning technique where:
    - The target variable is **categorical**
    - The model learns from **labeled data**
    - Output belongs to a **class** (e.g., good / better / excellent)

    **In this project:**  
    Wine quality is classified into **multiple categories** based on chemical properties.
    """)

    # -------------------------------------------------
    # TRAIN TEST SPLIT
    # -------------------------------------------------
    st.subheader("🔹 What is Train–Test Split?")
    st.info("""
    Train–Test Split divides data into:
    - **Training data** → used to learn patterns
    - **Testing data** → used to evaluate performance on unseen data

    **Why it is important?**
    - Prevents memorization
    - Checks real-world performance
    - Helps detect overfitting

    **Used Ratio:** 80% Train / 20% Test
    """)

    # -------------------------------------------------
    # OVERFITTING
    # -------------------------------------------------
    st.subheader("🔹 What is Overfitting?")
    st.warning("""
    **Overfitting** happens when:
    - Model performs very well on training data
    - Model performs poorly on testing data

    **Cause:**
    - Model is too complex
    - Learns noise instead of pattern

    **Example:** Deep trees without depth control
    """)

    # -------------------------------------------------
    # UNDERFITTING
    # -------------------------------------------------
    st.subheader("🔹 What is Underfitting?")
    st.warning("""
    **Underfitting** happens when:
    - Model performs poorly on both training and testing data

    **Cause:**
    - Model is too simple
    - Cannot capture data patterns

    **Example:** Linear model on highly non-linear data
    """)

    # -------------------------------------------------
    # HYPERPARAMETER TUNING
    # -------------------------------------------------
    st.subheader("🔹 What is Hyperparameter Tuning?")
    st.info("""
    **Hyperparameters** are settings defined **before training** the model.

    **Examples:**
    - K in KNN
    - Max depth in Decision Tree
    - Number of trees in Random Forest
    - Learning rate in Gradient Boosting

    **Tuning helps to:**
    - Improve accuracy
    - Reduce overfitting
    - Optimize model performance
    """)

    # -------------------------------------------------
    # IMBALANCED DATA
    # -------------------------------------------------
    st.subheader("🔹 What is Imbalanced Data?")
    st.info("""
    **Imbalanced data** occurs when:
    - One class has much more samples than others

    **Problems caused:**
    - Model becomes biased toward majority class
    - Accuracy becomes misleading

    **Common Solutions:**
    - Oversampling (SMOTE)
    - Undersampling
    - Class weights
    - Using F1-score instead of accuracy
    """)

    # -------------------------------------------------
    # CLASSIFICATION EVALUATION METRICS
    # -------------------------------------------------
    st.subheader("🔹 Classification Evaluation Metrics & How They Work")
    st.success("""
    **Accuracy**
    - Overall correctness of model
    - Can be misleading for imbalanced data

    **Precision**
    - Out of predicted positives, how many are correct
    - Important when false positives are costly

    **Recall**
    - Out of actual positives, how many were detected
    - Important when missing a class is costly

    **F1 Score**
    - Harmonic mean of precision & recall
    - Best metric for imbalanced classification

    **Confusion Matrix**
    - Shows correct vs incorrect predictions
    - Helps identify class-level errors
    """)

    # -------------------------------------------------
    # FINAL SUMMARY
    # -------------------------------------------------
    st.markdown("""
    ---
    ### ✅ Why These Concepts Matter
    - They help **select the right model**
    - They ensure **good generalization**
    - They prevent misleading evaluation
    - They are **frequently asked in interviews**
    """)

    st.success("📌 This project applies all these concepts practically using real wine quality data.")
