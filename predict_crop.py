
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from PIL import Image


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

print("Device:", device)


# ==========================================
# 2. LOAD TRAINED MODEL CHECKPOINT
# ==========================================

print("\nLoading trained CropCareAI model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(MODEL_PATH)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

class_names = checkpoint["class_names"]
num_classes = checkpoint["num_classes"]
image_size = checkpoint["image_size"]

print("Architecture:", checkpoint["architecture"])
print("Number of classes:", num_classes)
print("Image size:", image_size)


# ==========================================
# 3. CREATE EFFICIENTNET-B0
# ==========================================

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

print("\nModel loaded successfully!")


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
# 5. PREDICTION FUNCTION
# ==========================================

def predict_crop(image_path):

    if not os.path.isfile(image_path):
        print("\nERROR: Image file not found!")
        return

    try:
        image = Image.open(image_path).convert("RGB")

    except Exception as error:
        print("\nERROR opening image:", error)
        return

    input_tensor = prediction_transform(image)
    input_tensor = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=3,
            dim=1
        )

    print("\n====================================")
    print("       CROPCARE AI PREDICTION")
    print("====================================")

    print("\nTop 3 Predictions:\n")

    for rank in range(3):

        class_index = top_indices[0][rank].item()

        confidence = (
            top_probabilities[0][rank].item() * 100
        )

        predicted_class = class_names[class_index]

        print(
            f"{rank + 1}. {predicted_class}"
            f" - {confidence:.2f}%"
        )

    print("\n====================================")
    print("Prediction completed!")
    print("====================================")


# ==========================================
# 6. GET IMAGE PATH FROM USER
# ==========================================

print("\nSelect a crop image to test.")

image_path = input(
    "\nEnter complete image path: "
).strip().strip('"')

predict_crop(image_path)

