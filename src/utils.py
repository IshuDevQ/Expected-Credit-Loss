import json
import joblib
from pathlib import Path


def create_directories(*directories):
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)


def save_json(data, path):
    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def safe_divide(numerator, denominator):
    return numerator / (denominator + 1e-9)