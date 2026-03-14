import json
import pickle
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = Path("artifacts/model.pkl")
MODEL_INFO_PATH = Path("artifacts/model_info.json")


class SpineSample(BaseModel):
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Arquivo artifacts/model.pkl não encontrado. Execute 'python train_model.py' antes de subir a API."
        )

    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


def load_model_info() -> dict:
    if not MODEL_INFO_PATH.exists():
        raise FileNotFoundError(
            "Arquivo artifacts/model_info.json não encontrado. Execute 'python train_model.py' antes de subir a API."
        )

    return json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))


MODEL = load_model()
MODEL_INFO = load_model_info()
FEATURE_NAMES = MODEL_INFO["feature_names"]

app = FastAPI(
    title="Spine Diagnostic API",
    version="1.0.0",
    description="API HTTP para prever o diagnóstico da coluna vertebral com o melhor modelo entre KNN e Decision Tree.",
)


@app.get("/")
def root() -> dict:
    return {
        "message": "Spine Diagnostic API online.",
        "docs": "/docs",
        "best_model_name": MODEL_INFO["best_model_name"],
        "best_accuracy": MODEL_INFO["best_accuracy"],
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "best_model_name": MODEL_INFO["best_model_name"],
        "feature_names": FEATURE_NAMES,
    }


@app.post("/predict")
def predict(payload: SpineSample) -> dict:
    sample = [[getattr(payload, feature_name) for feature_name in FEATURE_NAMES]]
    prediction = MODEL.predict(sample)[0]

    response = {
        "prediction": prediction,
        "best_model_name": MODEL_INFO["best_model_name"],
    }

    if hasattr(MODEL, "predict_proba"):
        probabilities = MODEL.predict_proba(sample)[0]
        classes = MODEL.classes_.tolist()
        response["probabilities"] = {
            class_name: float(probability)
            for class_name, probability in zip(classes, probabilities)
        }

    return response
