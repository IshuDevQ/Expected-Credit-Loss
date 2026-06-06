import numpy as np
import pandas as pd

from src.config import DEFAULT_STATUSES


def clean_percentage_column(series):
    return (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .replace("nan", np.nan)
        .astype(float)
    )


def clean_term_column(series):
    return series.astype(str).str.extract(r"(\d+)").astype(float)


def clean_emp_length(series):
    cleaned = (
        series.astype(str)
        .str.replace("10+ years", "10", regex=False)
        .str.replace("< 1 year", "0", regex=False)
        .str.extract(r"(\d+)")
        .astype(float)
    )
    return cleaned


def create_credit_risk_features(df):
    df = df.copy()

    df["int_rate"] = clean_percentage_column(df["int_rate"])
    df["revol_util"] = clean_percentage_column(df["revol_util"])
    df["term_months"] = clean_term_column(df["term"])
    df["emp_length_clean"] = clean_emp_length(df["emp_length"])

    df["issue_d"] = pd.to_datetime(df["issue_d"], errors="coerce")
    df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], errors="coerce")

    df["credit_history_months"] = (
        (df["issue_d"] - df["earliest_cr_line"]).dt.days / 30
    )

    df["fico_average"] = (
        df["fico_range_low"] + df["fico_range_high"]
    ) / 2

    df["installment_to_income"] = df["installment"] / (df["annual_inc"] + 1)
    df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"] + 1)
    df["revol_balance_to_income"] = df["revol_bal"] / (df["annual_inc"] + 1)

    df["default_flag"] = df["loan_status"].isin(DEFAULT_STATUSES).astype(int)

    df["recovery_rate"] = df["recoveries"] / (df["funded_amnt"] + 1)
    df["recovery_rate"] = df["recovery_rate"].clip(0, 1)

    df["lgd"] = 1 - df["recovery_rate"]
    df["lgd"] = df["lgd"].clip(0, 1)

    df["ead"] = df["funded_amnt"] - df["total_rec_prncp"]
    df["ead"] = df["ead"].clip(lower=0)

    df["ead_ratio"] = df["ead"] / (df["funded_amnt"] + 1)
    df["ead_ratio"] = df["ead_ratio"].clip(0, 1)

    return df