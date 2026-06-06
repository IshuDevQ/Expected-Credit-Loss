import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

from src.config import TEST_PATH, PD_MODEL_PATH
from src.train_pd import FEATURES
from src.utils import load_model


def run_threshold_analysis():
    test_df = pd.read_csv(TEST_PATH)

    model = load_model(PD_MODEL_PATH)

    X_test = test_df[FEATURES]
    y_test = test_df["default_flag"]

    probabilities = model.predict_proba(X_test)[:, 1]

    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    rows = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        rows.append(
            {
                "threshold": threshold,
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1_score": f1_score(y_test, predictions, zero_division=0),
                "approval_rate": 1 - predictions.mean(),
                "decline_rate": predictions.mean(),
            }
        )

    result = pd.DataFrame(rows)
    print(result)

    result.to_csv("reports/pd_threshold_analysis.csv", index=False)


if __name__ == "__main__":
    run_threshold_analysis()