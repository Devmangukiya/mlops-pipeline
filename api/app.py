from fastapi import FastAPI, HTTPException
from typing import Union, List, Dict, Any
import pandas as pd
import mlflow
from mlflow.types.schema import DataType

app = FastAPI(title="House Price Prediction API")


MODEL_URI = "file:///C:/Users/dev_m/AppData/Roaming/zenml/local_stores/3f88eb45-c134-4ebd-872f-7e28d74eab01/mlruns/299821165031204055/a6f39d1e049d4aacb5b6fdb63a04555e/artifacts/model"

try:
    model = mlflow.pyfunc.load_model(MODEL_URI)
    print("✅ MLflow model loaded successfully")
except Exception as e:
    model = None
    print(f"❌ Failed to load MLflow model: {e}")


@app.get("/health")
def health():
    return {"status": "running"}

@app.post("/predict")
def predict(payload: Union[Dict[str, Any], List[Dict[str, Any]]]):

    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    if isinstance(payload, dict):
        payload = [payload]

    df = pd.DataFrame(payload)

    input_schema = model.metadata.get_input_schema().inputs

    for col in input_schema:
        name = col.name
        dtype = col.type

        if name not in df.columns:
            raise HTTPException(status_code=400, detail=f"Missing column: {name}")

        try:
            if dtype == DataType.long:
                df[name] = df[name].astype("int64")
            elif dtype == DataType.double:
                df[name] = df[name].astype("float64")
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported MLflow dtype: {dtype} for column {name}"
                )
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to cast column '{name}' to {dtype}: {e}"
            )

    # 🔹 Predict
    predictions = model.predict(df)

    return {
        "rows": len(df),
        "predictions": predictions.tolist()
    }
