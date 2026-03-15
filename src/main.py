from fastapi import FastAPI, status, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np

from src.predict import predict_data

app = FastAPI()

class WineData(BaseModel):
    alcohol: float
    malic_acid: float
    ash: float
    flavanoids: float

class WineResponse(BaseModel):
    response: int  # 0, 1, or 2 (three wine cultivars)

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    return {"status": "healthy"}


@app.get("/dataset-info")
def dataset_info():
    return {
        "dataset_name": "Wine Recognition Dataset",
        "source": "sklearn.datasets.load_wine",
        "problem_type": "Multi-class Classification",
        "feature_schema": {
            "alcohol": "float",
            "malic_acid": "float",
            "ash": "float",
            "flavanoids": "float"
        },
        "target_definition": {
            "0": "class_0",
            "1": "class_1",
            "2": "class_2"
        },
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "Wine Gradient Boosting Classifier",
        "model_type": "GradientBoostingClassifier",
        "framework": "scikit-learn",
        "model_version": "1.0.0",
        "inference_mode": "batch_and_single"
    }


@app.post("/predict", response_model=WineResponse)
async def predict_wine(wine_features: WineData):
    try:
        features = np.array([[
            wine_features.alcohol,
            wine_features.malic_acid,
            wine_features.ash,
            wine_features.flavanoids
        ]])

        prediction = predict_data(features)
        return WineResponse(response=int(prediction[0]))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-batch", response_model=list[WineResponse])
async def predict_wine_batch(wine_features: List[WineData]):
    try:
        features = np.array([
            [
                item.alcohol,
                item.malic_acid,
                item.ash,
                item.flavanoids
            ]
            for item in wine_features
        ])

        predictions = predict_data(features)

        return [
            WineResponse(response=int(pred))
            for pred in predictions
        ]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))