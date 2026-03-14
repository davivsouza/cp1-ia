import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_NAME = "Outcome"
DATA_PATH = Path("diabetes.csv")
MODEL_PATH = Path("artifacts/diabetes_model.pkl")
MODEL_INFO_PATH = Path("artifacts/diabetes_model_info.json")


def main() -> None:
    dataframe = pd.read_csv(DATA_PATH)
    treated_dataframe = dataframe.copy()

    zero_invalid_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    treated_dataframe[zero_invalid_columns] = treated_dataframe[zero_invalid_columns].replace(0, np.nan)

    X = treated_dataframe[FEATURE_NAMES]
    y = treated_dataframe[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    model_info = {
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "model_name": "Random Forest",
        "accuracy": accuracy,
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }
    MODEL_INFO_PATH.write_text(json.dumps(model_info, indent=2), encoding="utf-8")

    print(f"Modelo salvo em: {MODEL_PATH}")
    print(f"Metadados salvos em: {MODEL_INFO_PATH}")
    print(f"Acuracia: {accuracy:.4f}")


if __name__ == "__main__":
    main()
