"""
Crop screening API routes.
Handles image uploads and disease prediction.
"""

from fastapi import APIRouter, UploadFile, File

from backend.ml.predictor import CropDiseasePredictor

router = APIRouter()

predictor = CropDiseasePredictor()

@router.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    image_bytes = await file.read()

    result = predictor.predict(image_bytes)

    return result