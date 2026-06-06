from src.preprocess import preprocess_data
from src.train_pd import train_pd_model
from src.train_lgd import train_lgd_model
from src.train_ead import train_ead_model
from src.calculate_ecl import calculate_expected_credit_loss

from src.config import REPORT_DIR, METRICS_PATH
from src.utils import create_directories, save_json


def main():
    create_directories(REPORT_DIR)

    print("\nStep 1: Preprocessing data")
    preprocess_data(sample_size=300000)

    print("\nStep 2: Training PD model")
    pd_metrics = train_pd_model()

    print("\nStep 3: Training LGD model")
    lgd_metrics = train_lgd_model()

    print("\nStep 4: Training EAD model")
    ead_metrics = train_ead_model()

    print("\nStep 5: Calculating Expected Credit Loss")
    ecl_metrics = calculate_expected_credit_loss()

    metrics = {}
    metrics.update(pd_metrics)
    metrics.update(lgd_metrics)
    metrics.update(ead_metrics)
    metrics.update(ecl_metrics)

    save_json(metrics, METRICS_PATH)

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()