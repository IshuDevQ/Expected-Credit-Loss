import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DIR,
    TRAIN_PATH,
    TEST_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    DEFAULT_STATUSES,
    NON_DEFAULT_STATUSES,
)

from src.features import create_credit_risk_features
from src.utils import create_directories


RAW_COLUMNS = [
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "total_rec_prncp",
    "recoveries",
]


FINAL_COLUMNS = [
    "loan_amnt",
    "funded_amnt",
    "term_months",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length_clean",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "fico_average",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "credit_history_months",
    "installment_to_income",
    "loan_to_income",
    "revol_balance_to_income",
    "default_flag",
    "lgd",
    "ead",
    "ead_ratio",
]


def load_data(sample_size=300000):
    print("Loading raw LendingClub data...")

    df = pd.read_csv(
        RAW_DATA_PATH,
        usecols=lambda column: column in RAW_COLUMNS,
        low_memory=False,
    )

    df = df[df["loan_status"].isin(DEFAULT_STATUSES + NON_DEFAULT_STATUSES)]

    if sample_size is not None and len(df) > sample_size:
        df = df.sample(sample_size, random_state=RANDOM_STATE)

    return df


def preprocess_data(sample_size=300000):
    create_directories(PROCESSED_DIR)

    df = load_data(sample_size=sample_size)
    df = create_credit_risk_features(df)

    df = df[FINAL_COLUMNS]

    df = df.dropna(subset=["default_flag", "lgd", "ead_ratio"])

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["default_flag"],
    )

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print("Preprocessing completed.")
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")


if __name__ == "__main__":
    preprocess_data()