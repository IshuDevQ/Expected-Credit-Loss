import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from src.config import TRAIN_PATH, TEST_PATH, PD_MODEL_PATH, MODEL_DIR
from src.utils import create_directories, save_model


TARGET = "default_flag"

FEATURES = [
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
]


NUMERIC_FEATURES = [
    "loan_amnt",
    "funded_amnt",
    "term_months",
    "int_rate",
    "installment",
    "emp_length_clean",
    "annual_inc",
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
]


CATEGORICAL_FEATURES = [
    "grade",
    "sub_grade",
    "home_ownership",
    "verification_status",
    "purpose",
]


def build_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def train_pd_model():
    create_directories(MODEL_DIR)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    preprocessor = build_preprocessor()

    base_classifier = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", base_classifier),
        ]
    )

    calibrated_model = CalibratedClassifierCV(
        estimator=xgb_pipeline,
        method="isotonic",
        cv=3,
    )

    calibrated_model.fit(X_train, y_train)

    pd_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
    pd_predictions = (pd_probabilities >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, pd_probabilities)
    report = classification_report(y_test, pd_predictions, output_dict=True)
    matrix = confusion_matrix(y_test, pd_predictions).tolist()

    print("Calibrated PD model trained.")
    print(f"PD ROC-AUC: {roc_auc:.4f}")
    print(classification_report(y_test, pd_predictions))
    print(confusion_matrix(y_test, pd_predictions))

    print("Average actual default rate:", y_test.mean())
    print("Average predicted PD:", pd_probabilities.mean())

    save_model(calibrated_model, PD_MODEL_PATH)

    return {
        "pd_roc_auc": roc_auc,
        "pd_classification_report": report,
        "pd_confusion_matrix": matrix,
        "actual_default_rate": float(y_test.mean()),
        "average_predicted_pd": float(pd_probabilities.mean()),
    }


if __name__ == "__main__":
    train_pd_model()