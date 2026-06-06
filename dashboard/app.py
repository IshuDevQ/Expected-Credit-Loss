import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "ecl_predictions.csv"
SUMMARY_PATH = BASE_DIR / "reports" / "portfolio_summary.csv"


st.set_page_config(
    page_title="Expected Credit Loss Dashboard",
    layout="wide",
)


@st.cache_data
def load_data():
    predictions = pd.read_csv(PREDICTIONS_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    return predictions, summary


predictions, summary = load_data()

st.title("Expected Credit Loss Modeling Dashboard")

total_exposure = predictions["predicted_ead"].sum()
total_ecl = predictions["expected_credit_loss"].sum()
average_pd = predictions["predicted_pd"].mean()
average_lgd = predictions["predicted_lgd"].mean()
portfolio_loss_rate = total_ecl / total_exposure

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Predicted EAD", f"${total_exposure:,.0f}")
col2.metric("Expected Credit Loss", f"${total_ecl:,.0f}")
col3.metric("Average PD", f"{average_pd:.2%}")
col4.metric("Portfolio Loss Rate", f"{portfolio_loss_rate:.2%}")

st.subheader("Expected Loss by Risk Band")

fig1 = px.bar(
    summary,
    x="risk_band",
    y="total_expected_loss",
    text_auto=".2s",
    title="Expected Credit Loss by Risk Band",
)

st.plotly_chart(fig1, use_container_width=True)

st.subheader("Exposure Concentration by Risk Band")

fig2 = px.pie(
    summary,
    names="risk_band",
    values="total_predicted_ead",
    title="Predicted EAD Distribution",
)

st.plotly_chart(fig2, use_container_width=True)

st.subheader("PD vs Expected Credit Loss")

sample_df = predictions.sample(
    min(5000, len(predictions)),
    random_state=42,
)

fig3 = px.scatter(
    sample_df,
    x="predicted_pd",
    y="expected_credit_loss",
    color="risk_band",
    size="predicted_ead",
    hover_data=[
        "funded_amnt",
        "predicted_lgd",
        "predicted_ead",
        "expected_credit_loss",
    ],
    title="Customer-Level Expected Credit Loss",
)

st.plotly_chart(fig3, use_container_width=True)

st.subheader("Portfolio Summary by Risk Band")
st.dataframe(summary, use_container_width=True)

st.subheader("Top 50 Highest Expected Loss Accounts")

top_accounts = predictions.sort_values(
    "expected_credit_loss",
    ascending=False,
).head(50)

st.dataframe(
    top_accounts[
        [
            "funded_amnt",
            "predicted_pd",
            "predicted_lgd",
            "predicted_ead",
            "expected_credit_loss",
            "risk_band",
        ]
    ],
    use_container_width=True,
)