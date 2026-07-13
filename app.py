# ===============================================================
# LOAN APPROVAL ANALYTICS DASHBOARD
# Data Analyst Technical Assessment
#
# Developed using:
# - Streamlit
# - Plotly
# - Pandas
# - Scikit-Learn
#
# Author: Joseph Abuya
# ===============================================================

import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------

st.set_page_config(
    page_title="Loan Approval Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------

st.markdown("""
<style>

.main{
    background:#f8fafc;
}

h1{
    color:#0f172a;
}

.metric-card{
    background:white;
    padding:18px;
    border-radius:12px;
    box-shadow:0 2px 10px rgba(0,0,0,.08);
}

.sidebar .sidebar-content{
    background:#0f172a;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------

@st.cache_data
def load_data():

    df=pd.read_csv("loan_data.csv")

    df=df.drop_duplicates()

    return df

df=load_data()

# ---------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------

st.sidebar.image(
    "https://img.icons8.com/color/96/combo-chart--v1.png",
    width=80
)

st.sidebar.title("The Company")

page=st.sidebar.radio(

    "Navigation",

    [

        "Executive Dashboard",

        "Applicant Analysis",

        "Loan Analysis",

        "Credit Risk",

        "Machine Learning",

        "Recommendations"

    ]

)

st.sidebar.markdown("---")

st.sidebar.header("Filters")

gender=st.sidebar.multiselect(

    "Gender",

    options=sorted(df.person_gender.unique()),

    default=sorted(df.person_gender.unique())

)

education=st.sidebar.multiselect(

    "Education",

    options=sorted(df.person_education.unique()),

    default=sorted(df.person_education.unique())

)

ownership=st.sidebar.multiselect(

    "Home Ownership",

    options=sorted(df.person_home_ownership.unique()),

    default=sorted(df.person_home_ownership.unique())

)

purpose=st.sidebar.multiselect(

    "Loan Purpose",

    options=sorted(df.loan_intent.unique()),

    default=sorted(df.loan_intent.unique())

)

default_status=st.sidebar.multiselect(

    "Previous Default",

    options=sorted(df.previous_loan_defaults_on_file.unique()),

    default=sorted(df.previous_loan_defaults_on_file.unique())

)

filtered=df[

(df.person_gender.isin(gender))

&

(df.person_education.isin(education))

&

(df.person_home_ownership.isin(ownership))

&

(df.loan_intent.isin(purpose))

&

(df.previous_loan_defaults_on_file.isin(default_status))

]
# ===============================================================
# EXECUTIVE DASHBOARD
# ===============================================================

if page=="Executive Dashboard":

    st.title("📊 Loan Approval Analytics Dashboard")

    st.markdown("""
    Executive overview of the loan portfolio, applicant profile,
    approval performance and lending insights.
    """)

    st.divider()

    # ----------------------------------------------------------
    # KPI CARDS
    # ----------------------------------------------------------

    total_applicants=len(filtered)

    approval_rate=filtered.loan_status.mean()*100

    avg_income=filtered.person_income.mean()

    avg_loan=filtered.loan_amnt.mean()

    avg_credit=filtered.credit_score.mean()

    avg_interest=filtered.loan_int_rate.mean()

    col1,col2,col3=st.columns(3)

    col4,col5,col6=st.columns(3)

    with col1:
        st.metric(
            "Applicants",
            f"{total_applicants:,}"
        )

    with col2:
        st.metric(
            "Approval Rate",
            f"{approval_rate:.2f}%"
        )

    with col3:
        st.metric(
            "Average Income",
            f"KES {avg_income:,.0f}"
        )

    with col4:
        st.metric(
            "Average Loan",
            f"KES {avg_loan:,.0f}"
        )

    with col5:
        st.metric(
            "Average Credit Score",
            f"{avg_credit:.0f}"
        )

    with col6:
        st.metric(
            "Average Interest Rate",
            f"{avg_interest:.2f}%"
        )

    st.divider()

    # ----------------------------------------------------------
    # CHARTS
    # ----------------------------------------------------------

    left,right=st.columns(2)

    with left:

        approval=filtered.loan_status.value_counts()

        fig=px.pie(

            values=approval.values,

            names=["Rejected","Approved"],

            title="Loan Approval Distribution",

            hole=.55,

            color_discrete_sequence=px.colors.qualitative.Set2

        )

        st.plotly_chart(fig,use_container_width=True)

    with right:

        fig=px.histogram(

            filtered,

            x="person_income",

            nbins=40,

            title="Distribution of Annual Income",

            color_discrete_sequence=["royalblue"]

        )

        st.plotly_chart(fig,use_container_width=True)

    # ----------------------------------------------------------

    left,right=st.columns(2)

    with left:

        fig=px.histogram(

            filtered,

            x="loan_amnt",

            nbins=35,

            title="Loan Amount Distribution",

            color_discrete_sequence=["orange"]

        )

        st.plotly_chart(fig,use_container_width=True)

    with right:

        fig=px.histogram(

            filtered,

            x="credit_score",

            nbins=35,

            title="Credit Score Distribution",

            color_discrete_sequence=["green"]

        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # SUMMARY TABLE
    # ----------------------------------------------------------

    st.subheader("Executive Summary")

    summary=pd.DataFrame({

        "Metric":[

            "Applicants",

            "Approval Rate",

            "Average Income",

            "Average Loan",

            "Average Credit Score",

            "Average Interest Rate"

        ],

        "Value":[

            f"{total_applicants:,}",

            f"{approval_rate:.2f}%",

            f"KES {avg_income:,.0f}",

            f"KES {avg_loan:,.0f}",

            f"{avg_credit:.0f}",

            f"{avg_interest:.2f}%"

        ]

    })

    st.dataframe(summary,use_container_width=True)

    st.success(
        "The dashboard updates automatically whenever filters are changed."
    )
# ===============================================================
# APPLICANT ANALYSIS
# ===============================================================

if page == "Applicant Analysis":

    st.title("👥 Applicant Analysis")

    st.markdown("""
    Explore applicant demographic characteristics and how they relate to
    historical loan approval decisions.
    """)

    st.divider()

    # ----------------------------------------------------------
    # AGE DISTRIBUTION
    # ----------------------------------------------------------

    left, right = st.columns(2)

    with left:

        fig = px.histogram(

            filtered,

            x="person_age",

            nbins=30,

            title="Applicant Age Distribution",

            color_discrete_sequence=["royalblue"]

        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.box(

            filtered,

            y="person_age",

            title="Age Spread"

        )

        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------
    # GENDER
    # ----------------------------------------------------------

    left, right = st.columns(2)

    with left:

        gender_counts = (
            filtered.person_gender
            .value_counts()
            .reset_index()
        )

        gender_counts.columns = ["Gender", "Applicants"]

        fig = px.bar(

            gender_counts,

            x="Gender",

            y="Applicants",

            title="Applicants by Gender",

            color="Gender"

        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        gender_approval = (

            filtered.groupby("person_gender")["loan_status"]

            .mean()

            .reset_index()

        )

        gender_approval["loan_status"] *= 100

        fig = px.bar(

            gender_approval,

            x="person_gender",

            y="loan_status",

            title="Approval Rate by Gender",

            color="person_gender",

            labels={

                "person_gender":"Gender",

                "loan_status":"Approval Rate (%)"

            }

        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # EDUCATION
    # ----------------------------------------------------------

    left, right = st.columns(2)

    with left:

        education = (

            filtered.person_education

            .value_counts()

            .reset_index()

        )

        education.columns = [

            "Education",

            "Applicants"

        ]

        fig = px.bar(

            education,

            x="Education",

            y="Applicants",

            color="Education",

            title="Applicants by Education"

        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        education_rate = (

            filtered.groupby("person_education")["loan_status"]

            .mean()

            .reset_index()

        )

        education_rate["loan_status"] *= 100

        fig = px.bar(

            education_rate,

            x="person_education",

            y="loan_status",

            color="person_education",

            title="Approval Rate by Education",

            labels={

                "person_education":"Education",

                "loan_status":"Approval Rate (%)"

            }

        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # HOME OWNERSHIP
    # ----------------------------------------------------------

    ownership = (

        filtered.groupby(

            "person_home_ownership"

        )["loan_status"]

        .mean()

        .reset_index()

    )

    ownership["loan_status"] *= 100

    fig = px.bar(

        ownership,

        x="person_home_ownership",

        y="loan_status",

        color="person_home_ownership",

        title="Approval Rate by Home Ownership",

        labels={

            "person_home_ownership":"Home Ownership",

            "loan_status":"Approval Rate (%)"

        }

    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # BUSINESS INSIGHTS
    # ----------------------------------------------------------

    st.subheader("Business Insights")

    st.info("""

• Gender appears to have minimal influence on historical approval decisions.

• Education level shows relatively small differences in approval rates.

• Home ownership demonstrates noticeable variation and may warrant
further investigation alongside financial indicators.

• Demographic characteristics alone are insufficient for lending decisions
and should always be combined with affordability and credit history.

""")

# ===============================================================
# LOAN ANALYSIS
# ===============================================================

if page == "Loan Analysis":

    st.title("💰 Loan Analysis")

    st.markdown("""
    Analyze loan characteristics, affordability and approval trends across
    different loan purposes.
    """)

    st.divider()

    # ----------------------------------------------------------
    # LOAN PURPOSE
    # ----------------------------------------------------------

    left,right=st.columns(2)

    with left:

        purpose=filtered.loan_intent.value_counts().reset_index()

        purpose.columns=["Loan Purpose","Applicants"]

        fig=px.bar(

            purpose,

            x="Loan Purpose",

            y="Applicants",

            color="Loan Purpose",

            title="Loan Applications by Purpose"

        )

        st.plotly_chart(fig,use_container_width=True)

    with right:

        purpose_rate=(

            filtered.groupby("loan_intent")["loan_status"]

            .mean()

            .reset_index()

        )

        purpose_rate["loan_status"]*=100

        fig=px.bar(

            purpose_rate,

            x="loan_intent",

            y="loan_status",

            color="loan_intent",

            title="Approval Rate by Loan Purpose",

            labels={

                "loan_intent":"Loan Purpose",

                "loan_status":"Approval Rate (%)"

            }

        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # LOAN AMOUNT
    # ----------------------------------------------------------

    left,right=st.columns(2)

    with left:

        fig=px.histogram(

            filtered,

            x="loan_amnt",

            nbins=35,

            title="Loan Amount Distribution",

            color_discrete_sequence=["royalblue"]

        )

        st.plotly_chart(fig,use_container_width=True)

    with right:

        fig=px.box(

            filtered,

            y="loan_amnt",

            title="Loan Amount Spread"

        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # INTEREST RATE
    # ----------------------------------------------------------

    left,right=st.columns(2)

    with left:

        fig=px.histogram(

            filtered,

            x="loan_int_rate",

            nbins=30,

            title="Interest Rate Distribution",

            color_discrete_sequence=["orange"]

        )

        st.plotly_chart(fig,use_container_width=True)

    with right:

        fig=px.box(

            filtered,

            y="loan_int_rate",

            title="Interest Rate Spread"

        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # LOAN TO INCOME
    # ----------------------------------------------------------

    left,right=st.columns(2)

    with left:

        fig=px.histogram(

            filtered,

            x="loan_percent_income",

            nbins=30,

            title="Loan-to-Income Ratio Distribution",

            color_discrete_sequence=["green"]

        )

        st.plotly_chart(fig,use_container_width=True)

    with right:

        fig=px.scatter(

            filtered,

            x="person_income",

            y="loan_amnt",

            color="loan_status",

            title="Income vs Loan Amount",

            labels={

                "loan_status":"Approved"

            }

        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # AVERAGE LOAN BY PURPOSE
    # ----------------------------------------------------------

    avg_loan=(

        filtered.groupby("loan_intent")["loan_amnt"]

        .mean()

        .reset_index()

    )

    fig=px.bar(

        avg_loan,

        x="loan_intent",

        y="loan_amnt",

        color="loan_intent",

        title="Average Loan Amount by Purpose",

        labels={

            "loan_intent":"Loan Purpose",

            "loan_amnt":"Average Loan Amount"

        }

    )

    st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # BUSINESS INSIGHTS
    # ----------------------------------------------------------

    st.subheader("Business Insights")

    st.success("""

✔ Different loan purposes exhibit different approval rates.

✔ Loan affordability (loan amount relative to income) should remain
a core underwriting criterion.

✔ Higher loan amounts increase lender exposure and therefore require
stronger affordability assessment.

✔ Interest rate and affordability appear to be key drivers of lending
decisions.

✔ Management should continue balancing portfolio growth with prudent
risk management.

""")
# ===============================================================
# CREDIT RISK
# ===============================================================

if page == "Credit Risk":

    st.title("⚠️ Credit Risk Analysis")

    st.markdown("""
    Explore the major credit risk indicators associated with historical
    loan approval decisions.
    """)

    st.divider()

    # ----------------------------------------------------------
    # PREVIOUS DEFAULT HISTORY
    # ----------------------------------------------------------

    left, right = st.columns(2)

    with left:

        default_rate = (
            filtered.groupby("previous_loan_defaults_on_file")["loan_status"]
            .mean()
            .reset_index()
        )

        default_rate["loan_status"] *= 100

        fig = px.bar(
            default_rate,
            x="previous_loan_defaults_on_file",
            y="loan_status",
            color="previous_loan_defaults_on_file",
            title="Approval Rate by Previous Loan Default",
            labels={
                "previous_loan_defaults_on_file":"Previous Default",
                "loan_status":"Approval Rate (%)"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        default_counts = (
            filtered.previous_loan_defaults_on_file
            .value_counts()
            .reset_index()
        )

        default_counts.columns = ["Default History","Applicants"]

        fig = px.pie(
            default_counts,
            values="Applicants",
            names="Default History",
            hole=0.5,
            title="Applicants by Previous Default Status"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # CREDIT SCORE DISTRIBUTION
    # ----------------------------------------------------------

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            filtered,
            x="credit_score",
            nbins=30,
            color="loan_status",
            title="Credit Score Distribution",
            labels={"loan_status":"Approved"}
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.box(
            filtered,
            x="loan_status",
            y="credit_score",
            color="loan_status",
            title="Credit Score by Loan Outcome",
            labels={
                "loan_status":"Loan Status",
                "credit_score":"Credit Score"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # LOAN TO INCOME VS APPROVAL
    # ----------------------------------------------------------

    fig = px.box(
        filtered,
        x="loan_status",
        y="loan_percent_income",
        color="loan_status",
        title="Loan-to-Income Ratio by Loan Outcome",
        labels={
            "loan_status":"Loan Status",
            "loan_percent_income":"Loan % of Income"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # BUSINESS INSIGHTS
    # ----------------------------------------------------------

    st.subheader("Business Insights")

    st.success("""

### Key Risk Findings

• Applicants with previous loan defaults experience substantially lower approval rates.

• Credit score remains an important indicator of applicant creditworthiness.

• Applicants requesting loans that consume a larger proportion of their income generally present higher lending risk.

• Loan affordability and historical repayment behaviour should remain central components of credit risk assessment.

• Combining credit history, affordability and income produces more reliable lending decisions than relying on demographic characteristics alone.

""")

# ===============================================================
# MACHINE LEARNING
# ===============================================================

if page=="Machine Learning":

    st.title("🤖 Machine Learning Insights")

    st.markdown("""
    A Random Forest Classification model was developed to identify
    the variables that contribute most towards predicting loan approval.
    """)

    st.divider()

    # ----------------------------------------------------------
    # PREPARE DATA
    # ----------------------------------------------------------

    model_df = filtered.copy()

    X = model_df.drop("loan_status", axis=1)
    y = model_df["loan_status"]

    categorical = X.select_dtypes(include="object").columns
    numeric = X.select_dtypes(exclude="object").columns

    preprocessor = ColumnTransformer(

        transformers=[

            ("cat",
             OneHotEncoder(drop="first", handle_unknown="ignore"),
             categorical),

            ("num","passthrough",numeric)

        ]

    )

    model = Pipeline(

        steps=[

            ("preprocessor",preprocessor),

            ("classifier",
             RandomForestClassifier(
                 n_estimators=200,
                 random_state=42
             )
            )

        ]

    )

    X_train,X_test,y_train,y_test=train_test_split(

        X,

        y,

        test_size=0.30,

        random_state=42

    )

    model.fit(X_train,y_train)

    predictions=model.predict(X_test)

    accuracy=accuracy_score(y_test,predictions)

    st.metric(

        "Model Accuracy",

        f"{accuracy:.2%}"

    )

    st.divider()

    # ----------------------------------------------------------
    # FEATURE IMPORTANCE
    # ----------------------------------------------------------

    encoder = model.named_steps["preprocessor"]

    feature_names = encoder.get_feature_names_out()

    rf = model.named_steps["classifier"]

    importance = pd.DataFrame({

        "Feature":feature_names,

        "Importance":rf.feature_importances_

    })

    importance=importance.sort_values(

        "Importance",

        ascending=False

    )

    left,right=st.columns([2,1])

    with left:

        fig=px.bar(

            importance.head(10),

            x="Importance",

            y="Feature",

            orientation="h",

            color="Importance",

            title="Top 10 Most Important Predictors"

        )

        fig.update_layout(

            yaxis={"categoryorder":"total ascending"}

        )

        st.plotly_chart(fig,use_container_width=True)

    with right:

        st.subheader("Top Features")

        st.dataframe(

            importance.head(10),

            use_container_width=True

        )

    st.divider()

    # ----------------------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------------------

    cm=confusion_matrix(

        y_test,

        predictions

    )

    fig=px.imshow(

        cm,

        text_auto=True,

        color_continuous_scale="Blues",

        labels=dict(

            x="Predicted",

            y="Actual",

            color="Count"

        ),

        x=["Rejected","Approved"],

        y=["Rejected","Approved"]

    )

    fig.update_layout(

        title="Confusion Matrix"

    )

    st.plotly_chart(fig,use_container_width=True)

    st.divider()

    # ----------------------------------------------------------
    # CLASSIFICATION REPORT
    # ----------------------------------------------------------

    report=classification_report(

        y_test,

        predictions,

        output_dict=True

    )

    report_df=pd.DataFrame(report).transpose()

    st.subheader("Classification Report")

    st.dataframe(

        report_df,

        use_container_width=True

    )

    st.divider()

    # ----------------------------------------------------------
    # BUSINESS INTERPRETATION
    # ----------------------------------------------------------

    st.success("""

### Key Findings

• Previous loan default history is the strongest predictor of loan approval.

• Loan affordability (Loan-to-Income Ratio) is one of the most influential lending variables.

• Interest rate and applicant income contribute significantly to approval decisions.

• Credit score remains an important contributor, although less influential than previous default history within this dataset.

• Demographic variables such as age and gender contribute comparatively less to prediction.

These findings suggest that lending decisions should continue to prioritize behavioural and financial indicators over demographic characteristics.

""")
# ===============================================================
# RECOMMENDATIONS
# ===============================================================

if page=="Recommendations":

    st.title("📋 Executive Recommendations")

    st.markdown("""
    Based on exploratory analysis and the Random Forest model,
    the following recommendations are proposed for management.
    """)

    st.divider()

    # ----------------------------------------------------------
    # RECOMMENDATION CARDS
    # ----------------------------------------------------------

    col1,col2=st.columns(2)

    with col1:

        st.success("""

### 1️⃣ Strengthen Credit Risk Assessment

The strongest predictor of loan approval was previous loan default history.

Recommendation:

- Continue placing significant emphasis on historical repayment behaviour.
- Introduce automated flags for applicants with previous defaults.

""")

        st.info("""

### 2️⃣ Prioritize Affordability

Loan-to-income ratio was among the strongest predictors.

Recommendation:

- Ensure affordability calculations remain central to lending decisions.
- Consider defining acceptable debt burden thresholds.

""")

        st.warning("""

### 3️⃣ Review Interest Rate Strategy

Interest rate strongly influences approval decisions.

Recommendation:

- Periodically review pricing models to ensure rates accurately reflect borrower risk while remaining competitive.

""")

    with col2:

        st.success("""

### 4️⃣ Strengthen Income Verification

Annual income significantly contributes to approval.

Recommendation:

- Improve income verification processes.
- Explore alternative income verification methods for informal sector borrowers.

""")

        st.info("""

### 5️⃣ Expand Data-Driven Lending

Recommendation:

- Develop automated credit scoring models.
- Continuously monitor model performance.
- Retrain models using new lending data.

""")

        st.warning("""

### 6️⃣ Data Governance

Recommendation:

- Validate applicant data at entry.
- Remove unrealistic values (e.g., ages above 100 years).
- Improve data quality monitoring.

""")

    st.divider()

    # ----------------------------------------------------------
    # EXECUTIVE SUMMARY
    # ----------------------------------------------------------

    st.subheader("Executive Summary")

    summary = """

This analysis evaluated 44,990 loan applications to identify the factors
associated with historical loan approval decisions.

Key findings include:

• Previous loan default history emerged as the strongest predictor of loan approval.

• Loan affordability (loan-to-income ratio) and interest rate are major drivers
of lending decisions.

• Annual income contributes significantly to applicant approval.

• Demographic characteristics such as age and gender contribute comparatively
less to prediction.

The Random Forest model achieved approximately 92.8% prediction accuracy,
demonstrating strong predictive performance on this dataset.

Overall, lending decisions should continue prioritizing behavioural
and financial indicators while maintaining high standards of data quality.

"""

    st.write(summary)

    st.divider()

    # ----------------------------------------------------------
    # DOWNLOAD CLEAN DATASET
    # ----------------------------------------------------------

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(

        label="⬇️ Download Cleaned Dataset",

        data=csv,

        file_name="cleaned_loan_dataset.csv",

        mime="text/csv"

    )

        # ----------------------------------------------------------
    # DOWNLOAD EXECUTIVE SUMMARY
    # ----------------------------------------------------------

    st.download_button(

        label="⬇️ Download Executive Summary",

        data=summary,

        file_name="executive_summary.txt",

        mime="text/plain"

    )

    st.divider()

    # ----------------------------------------------------------
    # ABOUT
    # ----------------------------------------------------------

    st.subheader("About This Dashboard")

    st.markdown("""

**Project**

4G Capital Data Analytics Technical Assessment

**Objective**

To analyze historical loan approval data, identify key approval drivers,
and provide management with evidence-based lending recommendations.

**Tools Used**

- Python
- Streamlit
- Pandas
- Plotly
- Scikit-Learn
- Random Forest Classification

**Machine Learning Performance**

- Accuracy: **92.81%**

**Developed By**

Joseph Abuya

""")

    st.success("Dashboard Completed Successfully ✅")