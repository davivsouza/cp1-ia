import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


FEATURE_NAMES = ["V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_NAME = "diagnostic"
DATA_PATH = Path("questao_01.csv")
MODEL_PATH = Path("artifacts/model.pkl")
MODEL_INFO_PATH = Path("artifacts/model_info.json")


def build_models() -> dict[str, object]:
    return {
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }


def main() -> None:
    dataframe = pd.read_csv(DATA_PATH, index_col=0)
    X = dataframe[FEATURE_NAMES]
    y = dataframe[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    results: list[dict[str, object]] = []
    trained_models: dict[str, object] = {}

    for model_name, model in build_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = float(accuracy_score(y_test, predictions))

        results.append(
            {
                "model_name": model_name,
                "accuracy": accuracy,
                "classification_report": classification_report(
                    y_test,
                    predictions,
                    output_dict=True,
                    zero_division=0,
                ),
            }
        )
        trained_models[model_name] = model

    best_result = max(results, key=lambda item: item["accuracy"])
    best_model_name = str(best_result["model_name"])
    best_model = trained_models[best_model_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(best_model, model_file)

    model_info = {
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "best_model_name": best_model_name,
        "best_accuracy": best_result["accuracy"],
        "results": results,
    }
    MODEL_INFO_PATH.write_text(json.dumps(model_info, indent=2), encoding="utf-8")

    print(f"Melhor modelo: {best_model_name}")
    print(f"Acurácia: {best_result['accuracy']:.4f}")
    print(f"Modelo salvo em: {MODEL_PATH}")
    print(f"Metadados salvos em: {MODEL_INFO_PATH}")


if __name__ == "__main__":
    main()
