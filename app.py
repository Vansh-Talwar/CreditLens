
import pandas as pd
from pathlib import Path
import numpy as np
import altair as alt
import joblib
import streamlit as st


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "decision_tree_regularized_tuned.joblib"

THRESHOLD = 0.12840466926070038
BORDERLINE_MARGIN = 0.02



# --------------------------------------------------
# 2. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="CreditLens: Smart Credit Risk Checker",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 3. Load saved model
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
    model_loaded = True
except Exception as error:
    model_loaded = False
    st.error(f"Unable to load the trained model: {error}")



# --------------------------------------------------
# 3A. Global Decision Tree feature importance
# --------------------------------------------------

# --------------------------------------------------
# Dataset code mappings
# --------------------------------------------------

SEX_LABELS = {
    1: "Male",
    2: "Female"
}

EDUCATION_LABELS = {
    0: "Unspecified (0)",
    1: "Graduate school",
    2: "University",
    3: "High school",
    4: "Others",
    5: "Unknown (5)",
    6: "Unknown (6)"
}

MARRIAGE_LABELS = {
    0: "Unspecified (0)",
    1: "Married",
    2: "Single",
    3: "Others"
}

REPAYMENT_LABELS = {
    -2: "No consumption",
    -1: "Paid duly",
    0: "Revolving credit",
    1: "1-month delay",
    2: "2-month delay",
    3: "3-month delay",
    4: "4-month delay",
    5: "5-month delay",
    6: "6-month delay",
    7: "7-month delay",
    8: "8-month delay"
}

def get_feature_importance(model):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Encoded Feature": feature_names,
        "Importance": importances
    })



    # Preserve names such as BILL_AMT1 and PAY_AMT1
    original_columns = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]

    def find_original_feature(encoded_name):
        name = (
            encoded_name
            .replace("categorical__", "")
            .replace("numerical__", "")
        )

        for column in sorted(original_columns, key=len, reverse=True):
            if name == column or name.startswith(column + "_"):
                return column

        return name

    importance_df["Original Feature"] = (
        importance_df["Encoded Feature"]
        .apply(find_original_feature)
    )

    grouped = (
        importance_df.groupby("Original Feature")["Importance"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    return grouped

# --------------------------------------------------
# 4. Sidebar navigation
# --------------------------------------------------

st.sidebar.title("CreditLens")
st.sidebar.caption("Smart Credit Risk Checker")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Risk Assessment",
        "Portfolio Analytics"
    ]
)

st.sidebar.divider()


st.sidebar.markdown("### Model Information")

st.sidebar.write("**Model:** Regularized Decision Tree")
st.sidebar.write(f"**Threshold:** {THRESHOLD:.2%}")
st.sidebar.write("**Calibration:** Not calibrated")



# --------------------------------------------------
# 5. Main application
# --------------------------------------------------


st.title("CreditLens: Smart Credit Risk Checker")
st.subheader("Explainable Credit Risk & Early Intervention System")

st.markdown(
    """
    CreditLens is a credit-risk decision-support prototype that uses
    machine learning to identify customers who may be at risk of
    default. It combines customer-level risk assessment, global
    feature importance, and portfolio analytics to support
    proactive risk-management decisions.
    """
)


if model_loaded:
    st.success("Trained model loaded successfully.")
else:
    st.stop()


# --------------------------------------------------
# 6. Overview page
# --------------------------------------------------


if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training observations", "21,000")
    col2.metric("Primary model", "Regularized DT")
    col3.metric("Calibration", "Not calibrated")

    st.divider()

    st.subheader("Model Performance")

    st.write(
    "The Regularized Decision Tree was selected using validation data "
    "and evaluated on a 4,500-observation test split. "
    "The test split was also used in an earlier project iteration, "
    "so it should not be considered a completely untouched holdout."
    )

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    metric_col1.metric("PR-AUC", "0.5203")
    metric_col2.metric("ROC-AUC", "0.7623")
    metric_col3.metric("Recall", "82.53%")
    metric_col4.metric("F1 Score", "0.4639")

    st.divider()

    st.subheader("Model Selection")

    st.write(
        "Three syllabus-based algorithms were evaluated: "
        "Gaussian Naive Bayes, Decision Tree, and K-Nearest Neighbours."
    )

    st.write(
    "The Regularized Decision Tree was selected as the primary model "
    "because it achieved the lowest validation cost among the evaluated "
    "syllabus-based models under the illustrative 5:1 cost assumption. "
    "It also improved validation PR-AUC compared with the original "
    "Decision Tree."
    )

    st.info(
        "The decision threshold was selected using validation data. "
        "A missed defaulter is assumed to cost five times as much as "
        "a false alarm. This is an illustrative project assumption, "
        "not an established lender cost estimate."
    )

    st.caption(
        "PR-AUC and ROC-AUC evaluate ranking performance independently "
        "of the classification threshold. Recall and F1 use the "
        "validation-selected threshold. Regularized Decision Tree scores "
        "are not calibrated probabilities."
    )


# --------------------------------------------------
# 7. Customer Risk Assessment page
# --------------------------------------------------

elif page == "Customer Risk Assessment":

    st.header("Customer Risk Assessment")

    st.write(
    "Enter a customer's financial and repayment information "
    "to generate a Regularized Decision Tree score indicating "
    "the model's assessment of their risk of default next month."
    )

    st.caption(
        "Dataset monetary values are in New Taiwan Dollars (NTD). "
        "Enter values using the same units."
    )

    with st.form("customer_assessment_form"):

        # Customer profile
        st.subheader("1. Customer Profile")

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            limit_bal = st.number_input(
                "Credit Limit (NTD)",
                min_value=0,
                max_value=1000000,
                value=50000,
                step=5000
            )

        
        with col2:
            sex = st.selectbox(
                "Gender",
                options=[1, 2],
                format_func=lambda x: SEX_LABELS[x]
            )

        with col3:
            education = st.selectbox(
                "Education",
                options=[0, 1, 2, 3, 4, 5, 6],
                index=2,
                format_func=lambda x: EDUCATION_LABELS[x]
            )

        with col4:
            marriage = st.selectbox(
                "Marital Status",
                options=[0, 1, 2, 3],
                index=1,
                format_func=lambda x: MARRIAGE_LABELS[x]
            )

        with col5:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30,
                step=1
            )

        st.divider()

        # Repayment history
        st.subheader("2. Repayment History")

        st.caption(
            "Payment status codes: -2, -1, 0, 1, 2, etc. "
            "Use the original dataset coding."
        )

        repayment_options = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
        repayment_format = lambda x: f"{REPAYMENT_LABELS[x]} (code {x})"
        col1, col2, col3 = st.columns(3)

        with col1:
            pay_0 = st.selectbox(
                "September 2005 repayment status (PAY_0)",
                repayment_options,
                index=2,
                format_func=repayment_format
            )

            pay_2 = st.selectbox(
                "August 2005 repayment status (PAY_2)",
                repayment_options,
                index=2,
                format_func=repayment_format
            )

        with col2:
            pay_3 = st.selectbox(
                "July 2005 repayment status (PAY_3)",
                repayment_options,
                index=2,
                format_func=repayment_format
            )

            pay_4 = st.selectbox(
                "June 2005 repayment status (PAY_4)",
                repayment_options,
                index=2,
                format_func=repayment_format
            )

        with col3:
            pay_5 = st.selectbox(
                "May 2005 repayment status (PAY_5)",
                repayment_options,
                index=2,
                format_func=repayment_format
            )

            pay_6 = st.selectbox(
                "April 2005 repayment status (PAY_6)",
                repayment_options,
                index=2,
                format_func=repayment_format
            )

        st.divider()

        # Bill amounts
        st.subheader("3. Bill Amounts")

        st.caption("Enter the customer's monthly bill amounts in NTD.")

        bill_defaults = [5000, 4500, 4000, 3500, 3000, 2500]
        bill_values = {}

        bill_columns = st.columns(3)

        for i in range(1, 7):

            with bill_columns[(i - 1) % 3]:

                bill_values[f"BILL_AMT{i}"] = st.number_input(
                    f"BILL_AMT{i}",
                    min_value=-1000000,
                    max_value=1000000,
                    value=bill_defaults[i - 1],
                    step=1000
                )

        st.divider()

        # Previous payment amounts
        st.subheader("4. Previous Payment Amounts")

        st.caption("Enter actual amounts paid in NTD.")

        payment_defaults = [2000, 2000, 1500, 1500, 1000, 1000]
        payment_values = {}

        payment_columns = st.columns(3)

        for i in range(1, 7):

            with payment_columns[(i - 1) % 3]:

                payment_values[f"PAY_AMT{i}"] = st.number_input(
                    f"PAY_AMT{i}",
                    min_value=0,
                    max_value=1000000,
                    value=payment_defaults[i - 1],
                    step=500
                )

        st.divider()

        submitted = st.form_submit_button(
            "Assess Customer Risk",
            type="primary",
            use_container_width=True
        )

    
    # --------------------------------------------------
    # 7A. Run assessment only after form submission
    # --------------------------------------------------

    if submitted:

        customer = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
            "PAY_0": pay_0,
            "PAY_2": pay_2,
            "PAY_3": pay_3,
            "PAY_4": pay_4,
            "PAY_5": pay_5,
            "PAY_6": pay_6,
            **bill_values,
            **payment_values
        }

        customer_df = pd.DataFrame([customer])

        # Generate Regularized Decision Tree score
        score = model.predict_proba(customer_df)[0, 1]

        # Apply validation-selected threshold
        prediction = int(score >= THRESHOLD)

        
        # --------------------------------------------------
        # 7B. Risk classification
        # --------------------------------------------------

        st.divider()
        st.header("Risk Assessment Result")

        distance_from_threshold = abs(score - THRESHOLD)

        if distance_from_threshold <= BORDERLINE_MARGIN:

            st.warning(
                "BORDERLINE RISK: The model score is close to "
                "the decision threshold. Further review is recommended."
            )

        elif prediction == 1:

            st.error(
                "HIGHER RISK FLAG: The model score meets or "
                "exceeds the decision threshold."
            )

        else:

            st.success(
                "LOWER RISK FLAG: The model score is below "
                "the decision threshold."
            )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Regularized Decision Tree Score",
                f"{score:.2%}"
            )

        with result_col2:

            st.metric(
                "Decision Threshold",
                f"{THRESHOLD:.2%}"
            )

        st.info(
            "This score is generated by the Regularized Decision Tree and is not "
            "a calibrated probability of default. It is a decision-support "
            "signal, not a definitive lending decision."
        )


       
        # --------------------------------------------------
        # 7C. Individual Decision Tree explanation
        # --------------------------------------------------

        st.divider()

        st.subheader("How did the Regularized Decision Tree reach this score?")

        st.write(
            "The Regularized Decision Tree evaluates the customer through "
            "a sequence of feature-based conditions. The following steps "
            "show the conditions this customer satisfied as the model moved "
            "through the tree to reach its final prediction."
        )

        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]

        transformed_customer = preprocessor.transform(customer_df)

        decision_path = classifier.decision_path(transformed_customer)

        feature_names = preprocessor.get_feature_names_out()
        customer_values = (
            transformed_customer.toarray()[0]
            if hasattr(transformed_customer, "toarray")
            else np.asarray(transformed_customer)[0]
        )

        tree = classifier.tree_
        visited_nodes = decision_path.indices


        MONTHS = {
            "PAY_0": "September 2005",
            "PAY_2": "August 2005",
            "PAY_3": "July 2005",
            "PAY_4": "June 2005",
            "PAY_5": "May 2005",
            "PAY_6": "April 2005"
        }

        
        
        def explain_feature(feature_name, value, threshold):

            feature_name = feature_name.split("__")[-1]

            categorical_features = [
                "SEX", "EDUCATION", "MARRIAGE",
                "PAY_0", "PAY_2", "PAY_3",
                "PAY_4", "PAY_5", "PAY_6"
            ]

            matched_feature = next(
                (
                    name for name in categorical_features
                    if feature_name.startswith(name + "_")
                ),
                None
            )

            # Categorical features
            if matched_feature:

                category = feature_name[len(matched_feature) + 1:]
                category = int(float(category))

                matched = value > threshold

                if matched_feature.startswith("PAY_"):
                    month = MONTHS[matched_feature]
                    label = REPAYMENT_LABELS[category]

                    description = (
                        f"{month} repayment history "
                        f"{'fell into' if matched else 'did not fall into'} "
                        f"the {label.lower()} category."
                    )

                elif matched_feature == "EDUCATION":
                    label = EDUCATION_LABELS[category].lower()

                    description = (
                        f"The customer's education category "
                        f"{'was' if matched else 'was not'} {label}."
                    )

                elif matched_feature == "MARRIAGE":
                    label = MARRIAGE_LABELS[category].lower()

                    description = (
                        f"The customer's marital status "
                        f"{'was' if matched else 'was not'} {label}."
                    )

                elif matched_feature == "SEX":
                    label = SEX_LABELS[category].lower()

                    description = (
                        f"The customer "
                        f"{'is' if matched else 'is not'} {label}."
                    )

                return description

            # Numerical features
            readable_names = {
                "LIMIT_BAL": "Credit limit",
                "AGE": "Customer age",
                "PAY_AMT1": "September payment amount",
                "PAY_AMT2": "August payment amount",
                "PAY_AMT3": "July payment amount",
                "PAY_AMT4": "June payment amount",
                "PAY_AMT5": "May payment amount",
                "PAY_AMT6": "April payment amount",
                "BILL_AMT1": "September bill amount",
                "BILL_AMT2": "August bill amount",
                "BILL_AMT3": "July bill amount",
                "BILL_AMT4": "June bill amount",
                "BILL_AMT5": "May bill amount",
                "BILL_AMT6": "April bill amount"
            }

            readable_name = readable_names.get(
                feature_name,
                feature_name.replace("_", " ").title()
            )

            if feature_name == "AGE":
                actual_value = f"{value:,.0f} years"
                split_value = f"{threshold:,.2f} years"

            elif feature_name in ["LIMIT_BAL"] or feature_name.startswith(
                ("PAY_AMT", "BILL_AMT")
            ):
                actual_value = f"NTD {value:,.2f}"
                split_value = f"NTD {threshold:,.2f}"

            else:
                actual_value = f"{value:,.2f}"
                split_value = f"{threshold:,.2f}"

            if value <= threshold:
                comparison = "at or below"
            else:
                comparison = "above"

            return (
                f"{readable_name} was {actual_value}, "
                f"which was {comparison} the model's "
                f"split value of {split_value}."
            )



        explanations = []

        for node_id in visited_nodes:

            # Ignore leaf node
            if tree.children_left[node_id] == tree.children_right[node_id]:
                continue

            feature_index = tree.feature[node_id]
            threshold = tree.threshold[node_id]

            feature_name = feature_names[feature_index]
            feature_value = customer_values[feature_index]

            explanation = explain_feature(
                feature_name,
                feature_value,
                threshold
            )

            explanations.append(explanation)

        if explanations:

            for i, explanation in enumerate(explanations, start=1):
                st.markdown(f"**{i}.** {explanation}")

        else:
            st.write(
                "The model reached a decision without additional "
                "feature-based splits."
            )


        st.caption(
            "These statements describe the decision rules followed "
            "by the model. They do not establish that a particular "
            "factor causes a customer to default. The score is not "
            "a calibrated probability."
        )



        # --------------------------------------------------
        # 7D. Global model feature importance
        # --------------------------------------------------

        st.divider()

        st.subheader("What factors does the model rely on?")

        importance_df = get_feature_importance(model)

        top_features = importance_df.head(10).copy()

        st.write(
            "The following chart shows the most important input "
            "features across the trained Regularized Decision Tree. These are "
            "global model-level importances, not explanations of "
            "this individual customer's score."
        )

        importance_chart = alt.Chart(top_features).mark_bar().encode(
            x=alt.X(
                "Importance:Q",
                title="Feature importance"
            ),
            y=alt.Y(
                "Original Feature:N",
                sort="-x",
                title="Feature"
            ),
            tooltip=[
                "Original Feature",
                alt.Tooltip("Importance:Q", format=".4f")
            ]
        ).properties(
            height=350
        )

        st.altair_chart(
            importance_chart,
            use_container_width=True
        )

        st.caption(
            "Feature importance measures how much each feature "
            "contributes to the Regularized Decision Tree's splits. It does not "
            "show whether a feature increases or decreases an "
            "individual customer's risk score."
        )



# --------------------------------------------------
# 8. Portfolio Analytics page
# --------------------------------------------------

elif page == "Portfolio Analytics":

    st.header("Portfolio Analytics")

    st.write(
        "Analyse portfolio-level default risk, identify risk "
        "concentration, and prioritise customers for early intervention."
    )

    st.caption(
        "Historical evaluation portfolio: 4,500 observations from "
        "the UCI Default of Credit Card Clients dataset (2005). "
        "Actual outcomes are shown for retrospective evaluation."
    )

    PORTFOLIO_PATH = ROOT / "results" / "portfolio_scored.csv"

    if not PORTFOLIO_PATH.exists():

        st.error(
            "Portfolio scoring file not found. "
            "Please run: python src/score_portfolio.py"
        )

        st.stop()

    portfolio = pd.read_csv(PORTFOLIO_PATH)

    required_columns = [
        "LIMIT_BAL",
        "PAY_0",
        "Actual Default",
        "Predicted Default Score",
        "Predicted Default",
        "Risk Band"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in portfolio.columns
    ]

    if missing_columns:

        st.error(
            f"Portfolio file is missing columns: {missing_columns}. "
            "Please regenerate it using src/score_portfolio.py."
        )

        st.stop()

    # --------------------------------------------------
    # 8A. Portfolio-level metrics
    # --------------------------------------------------

    total_customers = len(portfolio)

    average_score = portfolio[
        "Predicted Default Score"
    ].mean()

    actual_defaults = portfolio["Actual Default"].sum()

    high_risk_customers = (
        portfolio["Risk Band"] == "High Risk"
    ).sum()

    high_risk_percentage = (
        high_risk_customers / total_customers * 100
        if total_customers > 0 else 0
    )

    st.subheader("Portfolio Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Average Model Score",
        f"{average_score:.2%}"
    )

    col3.metric(
        "Actual Defaults",
        f"{actual_defaults:,}"
    )

    col4.metric(
        "High-Risk Customers",
        f"{high_risk_customers:,}",
        f"{high_risk_percentage:.1f}% of portfolio"
    )

    st.caption(
        f"Actual historical defaults: {actual_defaults:,} | "
        f"Predicted positive classifications: "
        f"{portfolio['Predicted Default'].sum():,}"
    )

    st.info(
        "Regularized Decision Tree scores are not calibrated probabilities. "
        "The average score should not be interpreted as the expected "
        "default rate or expected number of defaults."
    )

    st.divider()

    # --------------------------------------------------
    # 8B. Risk band distribution
    # --------------------------------------------------

    st.subheader("Portfolio Risk Distribution")

    risk_order = [
        "Low Risk",
        "Moderate Risk",
        "High Risk"
    ]

    risk_counts = (
        portfolio["Risk Band"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
    )

    risk_distribution = pd.DataFrame({
        "Risk Category": risk_order,
        "Customers": [
            int(risk_counts[band])
            for band in risk_order
        ]
    })

    col1, col2 = st.columns([1.2, 1])

    with col1:

        st.write("**Customers by risk category**")

        distribution_chart = (
            alt.Chart(risk_distribution)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Risk Category:N",
                    sort=risk_order,
                    title=None,
                    axis=alt.Axis(labelAngle=0)
                ),
                y=alt.Y(
                    "Customers:Q",
                    title="Number of customers"
                ),
                tooltip=[
                    alt.Tooltip("Risk Category:N"),
                    alt.Tooltip("Customers:Q", format=",")
                ]
            )
            .properties(height=300)
        )

        st.altair_chart(
            distribution_chart,
            use_container_width=True
        )

    with col2:

        st.write("**Risk category breakdown**")

        risk_table = pd.DataFrame({
            "Risk Category": risk_order,
            "Customers": [
                int(risk_counts[band])
                for band in risk_order
            ],
            "Portfolio Share": [
                risk_counts[band] / total_customers
                if total_customers > 0 else 0
                for band in risk_order
            ]
        })

        st.dataframe(
            risk_table.style.format({
                "Customers": "{:,.0f}",
                "Portfolio Share": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Risk bands are defined relative to the validation-selected "
        "decision threshold. Low Risk: below half the threshold; "
        "Moderate Risk: from half the threshold to below the threshold; "
        "High Risk: at or above the threshold."
    )

    st.divider()

    # --------------------------------------------------
    # 8C. Model scores versus actual default rates
    # --------------------------------------------------

    st.subheader("Model Scores vs Actual Default Rates")

    risk_performance = (
        portfolio.groupby(
            "Risk Band",
            observed=False
        )
        .agg(
            Customers=("Actual Default", "size"),
            Average_Model_Score=(
                "Predicted Default Score",
                "mean"
            ),
            Actual_Default_Rate=(
                "Actual Default",
                "mean"
            ),
            Actual_Defaults=(
                "Actual Default",
                "sum"
            )
        )
        .reindex(risk_order)
        .reset_index()
    )

    risk_performance = risk_performance.rename(
        columns={
            "Risk Band": "Risk Category",
            "Average_Model_Score": "Average Model Score",
            "Actual_Default_Rate": "Actual Default Rate",
            "Actual_Defaults": "Actual Defaults"
        }
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Average model score and actual default rate**")

        comparison_data = risk_performance[
            [
                "Risk Category",
                "Average Model Score",
                "Actual Default Rate"
            ]
        ].melt(
            id_vars="Risk Category",
            var_name="Metric",
            value_name="Rate"
        )

        metric_order = [
            "Average Model Score",
            "Actual Default Rate"
        ]

        comparison_chart = (
            alt.Chart(comparison_data)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Risk Category:N",
                    sort=risk_order,
                    title=None,
                    axis=alt.Axis(labelAngle=0)
                ),
                xOffset=alt.XOffset(
                    "Metric:N",
                    sort=metric_order
                ),
                y=alt.Y(
                    "Rate:Q",
                    title="Score / observed default rate",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])
                ),
                color=alt.Color(
                    "Metric:N",
                    sort=metric_order,
                    title=None
                ),
                tooltip=[
                    alt.Tooltip("Risk Category:N"),
                    alt.Tooltip("Metric:N"),
                    alt.Tooltip("Rate:Q", format=".2%")
                ]
            )
            .properties(height=300)
        )

        st.altair_chart(
            comparison_chart,
            use_container_width=True
        )

    with col2:

        st.write("**Risk category performance**")

        st.dataframe(
            risk_performance.style.format({
                "Customers": "{:,.0f}",
                "Average Model Score": "{:.2%}",
                "Actual Default Rate": "{:.2%}",
                "Actual Defaults": "{:,.0f}"
            }),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Average model score is the mean Regularized Decision Tree score "
        "within each risk category. Actual default rate is the "
        "observed proportion of defaults in that category. "
        "These are different measures; model scores are not "
        "calibrated probabilities."
    )

    st.divider()

    # --------------------------------------------------
    # 8D. Risk concentration by repayment status
    # --------------------------------------------------

    st.subheader("Risk Concentration by Repayment Status")

    repayment_analysis = (
        portfolio.groupby(
            "PAY_0",
            sort=True,
            dropna=False
        )
        .agg(
            Customers=("Actual Default", "size"),
            Average_Model_Score=(
                "Predicted Default Score",
                "mean"
            ),
            Actual_Default_Rate=(
                "Actual Default",
                "mean"
            )
        )
        .reset_index()
    )

    repayment_analysis = repayment_analysis.rename(
        columns={
            "PAY_0": "Repayment Status Code",
            "Average_Model_Score": "Average Model Score",
            "Actual_Default_Rate": "Actual Default Rate"
        }
    )

    # Convert repayment codes into readable labels
    repayment_analysis["Repayment Status"] = (
        repayment_analysis["Repayment Status Code"]
        .map(REPAYMENT_LABELS)
    )

    # Arrange columns for display
    repayment_analysis = repayment_analysis[
        [
            "Repayment Status",
            "Customers",
            "Average Model Score",
            "Actual Default Rate"
        ]
    ]


    st.dataframe(
        repayment_analysis.style.format({
            "Customers": "{:,.0f}",
            "Average Model Score": "{:.2%}",
            "Actual Default Rate": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "PAY_0 represents the most recent repayment status "
        "recorded in the dataset. Higher codes generally indicate "
        "more severe repayment delays."
    )

    st.divider()

    # --------------------------------------------------
    # 8E. Credit limit distribution by risk category
    # --------------------------------------------------

    st.subheader("Credit Limit Distribution by Risk Category")

    credit_limit_analysis = (
        portfolio.groupby(
            "Risk Band",
            observed=False
        )
        .agg(
            Customers=("LIMIT_BAL", "size"),
            Average_Credit_Limit=("LIMIT_BAL", "mean"),
            Total_Assigned_Credit_Limits=("LIMIT_BAL", "sum")
        )
        .reindex(risk_order)
        .reset_index()
    )

    credit_limit_analysis = credit_limit_analysis.rename(
        columns={
            "Risk Band": "Risk Category",
            "Average_Credit_Limit": "Average Credit Limit (NT$)",
            "Total_Assigned_Credit_Limits": (
                "Total Assigned Credit Limits (NT$)"
            )
        }
    )

    st.dataframe(
        credit_limit_analysis.style.format({
            "Customers": "{:,.0f}",
            "Average Credit Limit (NT$)": "NT$ {:,.0f}",
            "Total Assigned Credit Limits (NT$)": "NT$ {:,.0f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Credit limits represent assigned credit capacity, not "
        "outstanding balances or actual bank loss exposure."
    )

    st.divider()

    # --------------------------------------------------
    # 8F. High-risk customer prioritisation
    # --------------------------------------------------

    st.subheader("Priority Customers for Early Intervention")

    high_risk_portfolio = (
        portfolio[
            portfolio["Risk Band"] == "High Risk"
        ]
        .copy()
        .sort_values(
            "Predicted Default Score",
            ascending=False
        )
        .reset_index(drop=True)
    )

    if not high_risk_portfolio.empty:

        high_risk_display = high_risk_portfolio[
            [
                "AGE",
                "EDUCATION",
                "MARRIAGE",
                "LIMIT_BAL",
                "PAY_0",
                "Predicted Default Score",
                "Risk Band"
            ]
        ].head(10).copy()

        high_risk_display.insert(
            0,
            "Sample Record",
            range(1, len(high_risk_display) + 1)
        )

        high_risk_display = high_risk_display.rename(
            columns={
                "AGE": "Age",
                "EDUCATION": "Education Code",
                "MARRIAGE": "Marriage Code",
                "LIMIT_BAL": "Credit Limit (NT$)",
                "PAY_0": "Recent Repayment Status"
            }
        )
        # Convert dataset codes into readable labels
        high_risk_display["Education Code"] = (
            high_risk_display["Education Code"].map(EDUCATION_LABELS)
        )

        high_risk_display["Marriage Code"] = (
            high_risk_display["Marriage Code"].map(MARRIAGE_LABELS)
        )

        high_risk_display["Recent Repayment Status"] = (
            high_risk_display["Recent Repayment Status"].map(REPAYMENT_LABELS)
        )

        st.dataframe(
            high_risk_display.style.format({
                "Credit Limit (NT$)": "NT$ {:,.0f}",
                "Predicted Default Score": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "These are the ten highest-scoring records in the "
            "historical evaluation sample, not verified live "
            "customer identities. High-risk flags indicate cases "
            "that may warrant further review, not automatic denial."
        )

    else:

        st.info("No high-risk customers were identified.")

    st.divider()

    st.caption(
    "CreditLens: Smart Credit Risk Checker | "
    "Historical test-set analysis | Model: Regularized Decision Tree"
    )
