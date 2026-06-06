import pandas as pd
import numpy as np


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.config import TRAIN_PATH, TEST_PATH, LGD_MODEL_PATH, MODEL_DIR
from src.train_pd import FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.utils import create_directories, save_model


TARGET = "lgd"


def build_regression_preprocessor():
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

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return preprocessor


def train_lgd_model():
    create_directories(MODEL_DIR)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    train_defaulted = train_df[train_df["default_flag"] == 1]
    test_defaulted = test_df[test_df["default_flag"] == 1]

    X_train = train_defaulted[FEATURES]
    y_train = train_defaulted[TARGET]

    X_test = test_defaulted[FEATURES]
    y_test = test_defaulted[TARGET]

    model = Pipeline(
        steps=[
            ("preprocessor", build_regression_preprocessor()),
            (
                "regressor",
                XGBRegressor(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    predictions = predictions.clip(0, 1)

    mae = mean_absolute_error(y_test, predictions)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("LGD model trained.")
    print(f"LGD MAE: {mae:.4f}")
    print(f"LGD RMSE: {rmse:.4f}")
    print(f"LGD R2: {r2:.4f}")

    save_model(model, LGD_MODEL_PATH)

    return {
        "lgd_mae": mae,
        "lgd_rmse": rmse,
        "lgd_r2": r2,
    }


if __name__ == "__main__":
    train_lgd_model()