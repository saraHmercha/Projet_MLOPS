from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import joblib
import io
import os


app = FastAPI()

MODEL_PATH = "logistic_model.pkl"
SCALER_PATH = "scaler.pkl"
CLASSES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
]


def load_model_and_scaler():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def preprocess_image(image_bytes, scaler):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("L")
        image = image.resize((64, 64))
        image_array = np.array(image).flatten()
        image_scaled = scaler.transform([image_array])
        return image_scaled
    except Exception as e:
        raise ValueError(f"Erreur dans le prétraitement de l’image : {e}")


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        model, scaler = load_model_and_scaler()
        image_data = preprocess_image(contents, scaler)
        prediction = model.predict(image_data)[0]
        class_name = (
            CLASSES[prediction] if prediction < len(CLASSES) else str(prediction)
        )
        return JSONResponse(content={"prediction": class_name}, status_code=200)
    except FileNotFoundError as fnf_error:
        raise HTTPException(status_code=404, detail=str(fnf_error))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur prédiction : {e}")
