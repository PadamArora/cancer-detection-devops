from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load artifacts
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

@app.get("/")
def home():
    return {"message": "Cancer Prediction API 🚀"}

@app.post("/predict")
def predict(data: dict):
    try:
        input_data = []

        # Ensure correct column order
        for col in columns:
            value = data[col]
            input_data.append(value)

        # Convert to numpy
        input_array = np.array(input_data).reshape(1, -1)

        # Scale
        input_array = scaler.transform(input_array)

        # Predict
        pred = model.predict(input_array)[0]
        prob = model.predict_proba(input_array)[0][1]

        return {
            "cancer": int(pred),  # 1 = malignant, 0 = benign
            "probability": float(prob)
        }

    except Exception as e:
        return {"error": str(e)}