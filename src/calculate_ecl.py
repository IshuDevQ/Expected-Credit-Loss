import pandas as pd

from src.config import (
    TEST_PATH,
    PD_MODEL_PATH,
    LGD_MODEL_PATH,
    EAD_MODEL_PATH,
    PREDICTIONS_PATH,
    PORTFOLIO_SUMMARY_PATH,
    PROCESSED_DIR,
    REPORT_DIR,
)

from src.train_pd import FEATURES
from src.utils import create_directories, load_model


def assign_risk_band(pd_value):
    if pd_value < 0.05:
        return "Low Risk"
    elif pd_value < 0.15:
        return "Medium Risk"
    elif pd_value < 0.30:
        return "High Risk"
    else:
        return "Very High Risk"


def calculate_expected_credit_loss():
    create_directories(PROCESSED_DIR, REPORT_DIR)

    df = pd.read_csv(TEST_PATH)

    pd_model = load_model(PD_MODEL_PATH)
    lgd_model = load_model(LGD_MODEL_PATH)
    ead_model = load_model(EAD_MODEL_PATH)

    X = df[FEATURES]

    df["predicted_pd"] = pd_model.predict_proba(X)[:, 1]
    df["predicted_lgd"] = lgd_model.predict(X).clip(0, 1)
    df["predicted_ead_ratio"] = ead_model.predict(X).clip(0, 1)

    df["predicted_ead"] = df["predicted_ead_ratio"] * df["funded_amnt"]

    df["expected_credit_loss"] = (
        df["predicted_pd"]
        * df["predicted_lgd"]
        * df["predicted_ead"]
    )

    df["risk_band"] = df["predicted_pd"].apply(assign_risk_band)

    total_exposure = df["predicted_ead"].sum()
    total_expected_loss = df["expected_credit_loss"].sum()
    portfolio_loss_rate = total_expected_loss / total_exposure

    summary = (
        df.groupby("risk_band")
        .agg(
            number_of_loans=("loan_amnt", "count"),
            total_funded_amount=("funded_amnt", "sum"),
            total_predicted_ead=("predicted_ead", "sum"),
            total_expected_loss=("expected_credit_loss", "sum"),
            average_pd=("predicted_pd", "mean"),
            average_lgd=("predicted_lgd", "mean"),
            average_ead=("predicted_ead", "mean"),
        )
        .reset_index()
    )

    summary["loss_contribution_percent"] = (
        summary["total_expected_loss"] / total_expected_loss * 100
    )

    df.to_csv(PREDICTIONS_PATH, index=False)
    summary.to_csv(PORTFOLIO_SUMMARY_PATH, index=False)

    print("Expected Credit Loss calculation completed.")
    print(f"Total predicted EAD: {total_exposure:,.2f}")
    print(f"Total expected credit loss: {total_expected_loss:,.2f}")
    print(f"Portfolio expected loss rate: {portfolio_loss_rate:.4%}")

    return {
        "total_predicted_ead": total_exposure,
        "total_expected_credit_loss": total_expected_loss,
        "portfolio_expected_loss_rate": portfolio_loss_rate,
    }


if __name__ == "__main__":
    calculate_expected_credit_loss()