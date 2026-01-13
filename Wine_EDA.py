import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# Page Config
# =====================================================
st.set_page_config(
    page_title="Wine Quality Analytics 🍷",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# ADVANCED STYLING (COLORS + EMOJIS)
# =====================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* App Background */
.stApp {
    background: linear-gradient(135deg, #fdfcfb, #f5ebe0);
}

/* Hero Banner */
.hero {
    background: linear-gradient(120deg, #370617, #6a040f, #9d0208);
    padding: 35px;
    border-radius: 24px;
    color: white;
    text-align: center;
    box-shadow: 0 18px 40px rgba(0,0,0,0.35);
}

/* KPI Cards */
.kpi {
    background: linear-gradient(135deg, #ffffff, #fff1f1);
    border-radius: 20px;
    padding: 22px;
    text-align: center;
    box-shadow: 0 12px 28px rgba(0,0,0,0.12);
    transition: all 0.3s ease;
}
.kpi:hover {
    transform: translateY(-8px);
    box-shadow: 0 18px 35px rgba(0,0,0,0.2);
}

/* Section Titles */
.section-title {
    font-size: 28px;
    font-weight: 700;
    color: #6a040f;
    margin-top: 10px;
}

/* Divider */
.divider {
    height: 4px;
    background: linear-gradient(to right, #6a040f, #ff758f, #ffd166);
    border-radius: 10px;
    margin: 25px 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #fff0f3, #fde2e4);
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    font-size: 17px;
    font-weight: 700;
}

/* Insight Box */
.insight {
    background: linear-gradient(135deg, #edf2fb, #e2eafc);
    padding: 16px;
    border-radius: 14px;
    border-left: 6px solid #6a040f;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HERO HEADER
# =====================================================
st.markdown("""
<div class="hero">
    <h1>🍷 Wine Quality Analytics Dashboard</h1>
    <h4>📊 Univariate • 🔗 Bivariate • 🧩 Multivariate Insights</h4>
    <p>Turning wine chemistry into data-driven decisions 🍇📈</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

# =====================================================
# Load Data
# =====================================================
df = pd.read_csv(r"C:\Users\Admin\OneDrive\Desktop\Innomatics\ML Project\Wine.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# =====================================================
# KPI METRICS
# =====================================================
c1, c2, c3, c4 = st.columns(4)

c1.markdown(f"<div class='kpi'>📄 <b>Total Rows</b><br>{df.shape[0]}</div>", unsafe_allow_html=True)
c2.markdown(f"<div class='kpi'>📊 <b>Total Columns</b><br>{df.shape[1]}</div>", unsafe_allow_html=True)
c3.markdown(f"<div class='kpi'>🍷 <b>Good Wines</b><br>{df['good'].sum()}</div>", unsafe_allow_html=True)
c4.markdown(f"<div class='kpi'>⚠️ <b>Not Good Wines</b><br>{len(df) - df['good'].sum()}</div>", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

# =====================================================
# TABS
# =====================================================
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "🔍 Univariate", "🔗 Bivariate", "🧩 Multivariate"]
)

num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

# =====================================================
# TAB 1 — OVERVIEW
# =====================================================
with tab1:
    st.markdown("<div class='section-title'>📊 Dataset Overview</div>", unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True)

    with st.expander("📌 Column Information"):
        st.write("🔢 Numerical Columns:", num_cols)
        st.write("🔤 Categorical Columns:", cat_cols)

# =====================================================
# TAB 2 — UNIVARIATE (FINAL)
# =====================================================
with tab2:
    st.markdown("<div class='section-title'>🔍 Univariate Analysis</div>", unsafe_allow_html=True)

    vtype = st.radio(
        "Choose Variable Type 👇",
        ["Numerical 🔢", "Categorical 🔤"],
        horizontal=True
    )

    if "Numerical" in vtype:
        col = st.selectbox("Select Numerical Feature 📈", num_cols)

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(f"<div class='kpi'>📊 Mean<br><b>{df[col].mean():.2f}</b></div>", unsafe_allow_html=True)
        k2.markdown(f"<div class='kpi'>📍 Median<br><b>{df[col].median():.2f}</b></div>", unsafe_allow_html=True)
        k3.markdown(f"<div class='kpi'>📉 Min<br><b>{df[col].min():.2f}</b></div>", unsafe_allow_html=True)
        k4.markdown(f"<div class='kpi'>📈 Max<br><b>{df[col].max():.2f}</b></div>", unsafe_allow_html=True)

        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(df[col], kde=True, color="#6a040f", ax=ax[0])
        sns.boxplot(y=df[col], color="#ffd6d6", ax=ax[1])

        ax[0].set_title(f"📊 Distribution of {col}")
        ax[1].set_title(f"📦 Outliers in {col}")

        st.pyplot(fig)

        st.markdown(f"""
        <div class="insight">
        🔍 <b>Insight:</b><br>
        Understanding the distribution and outliers of <b>{col}</b> is essential
        before feature scaling and model training.
        </div>
        """, unsafe_allow_html=True)

    else:
        cat_plot = st.selectbox(
            "Select Categorical Analysis 🧭",
            ["Wine Quality 🍷", "Good vs Not Good 🎯"]
        )

        if "Wine Quality" in cat_plot:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.countplot(x="quality", data=df, color="#9d0208", ax=ax)

            for container in ax.containers:
                ax.bar_label(container)

            ax.set_title("🍷 Wine Quality Distribution")
            st.pyplot(fig)

        else:
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.pie(
                df["good"].value_counts(),
                labels=["Good 🍾", "Not Good ⚠️"],
                autopct="%1.0f%%",
                startangle=90,
                explode=(0.05, 0.05)
            )
            ax.set_title("🎯 Good vs Not Good Wines")
            st.pyplot(fig)

# =====================================================
# TAB 3 — BIVARIATE
# =====================================================
with tab3:
    st.markdown("<div class='section-title'>🔗 Bivariate Analysis</div>", unsafe_allow_html=True)

    bivar = st.selectbox(
        "Select Relationship 🔍",
        ["Alcohol 🍶 vs Quality 🍷", "Volatile Acidity 🧪 vs Quality 🍷", "Quality 🍷 vs Color 🎨"]
    )

    if "Alcohol" in bivar:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(x="quality", y="alcohol", data=df, estimator="mean", ci=None, color="#ff6b6b", ax=ax)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f")
        st.pyplot(fig)

    elif "Volatile" in bivar:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(x="quality", y="volatile_acidity", data=df, estimator="mean", ci=None, color="#ffd166", ax=ax)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f")
        st.pyplot(fig)

    else:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.countplot(x="quality", hue="color", data=df, ax=ax)
        for c in ax.containers:
            ax.bar_label(c)
        st.pyplot(fig)

# =====================================================
# TAB 4 — MULTIVARIATE
# =====================================================
with tab4:
    st.markdown("<div class='section-title'>🧩 Multivariate Analysis</div>", unsafe_allow_html=True)

    df_num = df.select_dtypes(include=["int64", "float64"])

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df_num.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.6, ax=ax)
    ax.set_title("🔥 Correlation Heatmap (Numerical Features)")
    st.pyplot(fig)

# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<hr>
<center>✨ by <b>Kalpesh</b> | Wine Quality Analytics | Streamlit 🍷</center>
""", unsafe_allow_html=True)