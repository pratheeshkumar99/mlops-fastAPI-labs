# FastAPI Wine Classification - MLOps

This project demonstrates a simple **ML inference service** built using **FastAPI** and **scikit-learn**.  
It exposes REST APIs for **single and batch predictions**, along with **model metadata** and **dataset metadata** endpoints.

The goal is to showcase a clean, minimal FastAPI + ML setup suitable for demos and learning MLOps fundamentals.

---

## Project Structure

```
mlops-fastapi-lab/
├── ml_model/
│   └── wine_model.pkl   # Trained GradientBoostingClassifier Base Model
├── src/
│   ├── __init__.py
│   ├── data.py          # Data loading & splitting logic
│   ├── main.py          # FastAPI app and API routes
│   ├── predict.py       # Model loading and inference logic
│   └── train.py         # Model Training and saving logic
├── README.md
└── requirements.txt
```

---

## Model Information

- **Model Type**: GradientBoostingClassifier  
- **Framework**: scikit-learn  
- **Problem Type**: Multi-class Classification  
- **Prediction Output**:
  - `0` → Class 0
  - `1` → Class 1
  - `2` → Class 2

---

## Dataset Information

- **Dataset**: Wine Recognition Dataset
- **Source**: `sklearn.datasets.load_wine`
- **Features Used**:
  - alcohol
  - malic_acid
  - ash
  - flavanoids

---

## Setup Instructions

### 1. Create and activate virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python src/train.py
```

### 4. Run the FastAPI server
```bash
uvicorn src.main:app --reload
```

The server will start at:
```
http://127.0.0.1:8000
```

Swagger UI (API docs):
```
http://127.0.0.1:8000/docs
```

---

## Available APIs

### Health Check
```
GET /
```

### Model Metadata
```
GET /model-info
```

### Dataset Metadata
```
GET /dataset-info
```

### Single Prediction
```
POST /predict
```

**Request body:**
```json
{
  "alcohol": 13.2,
  "malic_acid": 1.78,
  "ash": 2.14,
  "flavanoids": 2.7
}
```

### Batch Prediction
```
POST /predict-batch
```

**Request body:**
```json
[
  {"alcohol": 13.2, "malic_acid": 1.78, "ash": 2.14, "flavanoids": 2.7},
  {"alcohol": 12.0, "malic_acid": 3.50, "ash": 2.80, "flavanoids": 1.2}
]
```

---

