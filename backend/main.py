
import os
from io import BytesIO

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import models, transforms

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# ==========================================
# 1. PATHS AND DEVICE
# ==========================================

PROJECT_DIR = r"C:\CropCareAI"

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "training_results",
    "best_cropcare_model.pth"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="CropCareAI API",
    description="AI-powered Crop Disease Detection API",
    version="1.0.0"
)
# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

print("Loading CropCareAI model...")
print("Device:", device)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(MODEL_PATH)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

class_names = checkpoint["class_names"]
num_classes = checkpoint["num_classes"]
image_size = checkpoint["image_size"]

model = models.efficientnet_b0(weights=None)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

print("CropCareAI model loaded successfully!")


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

prediction_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 5. HOME API
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to CropCareAI API!",
        "status": "API is running successfully"
    }


# ==========================================
# 6. HEALTH API
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(device)
    }


# ==========================================
# 7. PREDICTION API
# ==========================================

@app.post("/predict")
async def predict_crop(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file selected"
        )

    try:
        contents = await file.read()

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    input_tensor = prediction_transform(image)

    input_tensor = input_tensor.unsqueeze(0).to(device)

    with torch.inference_mode():

        outputs = model(input_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=min(3, num_classes),
            dim=1
        )

    predictions = []

    for rank in range(top_indices.shape[1]):

        class_index = top_indices[0][rank].item()

        confidence = (
            top_probabilities[0][rank].item() * 100
        )

        predictions.append({
            "rank": rank + 1,
            "disease": class_names[class_index],
            "confidence": round(confidence, 2)
        })

    return {
        "filename": file.filename,
        "predictions": predictions,
        "device": str(device)
    }
