
import os
import copy
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = r"C:\CropCareAI"

TRAIN_DIR = os.path.join(
    PROJECT_DIR, "data", "combined_v1", "Train"
)

VAL_DIR = os.path.join(
    PROJECT_DIR, "data", "combined_v1", "Validation"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR, "training_results"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 8
LEARNING_RATE = 0.0001
PATIENCE = 3
NUM_WORKERS = 0

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n===================================")
print("       CROPCARE AI TRAINING")
print("===================================")

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU Memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2
        ),
        "GB"
    )


# ==========================================
# 3. CHECK DATASET PATHS
# ==========================================

if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(
        f"Training folder not found: {TRAIN_DIR}"
    )

if not os.path.exists(VAL_DIR):
    raise FileNotFoundError(
        f"Validation folder not found: {VAL_DIR}"
    )


# ==========================================
# 4. IMAGE TRANSFORMS
# ==========================================

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=15),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 5. LOAD DATASET
# ==========================================

print("\nLoading dataset...")

train_dataset = datasets.ImageFolder(
    root=TRAIN_DIR,
    transform=train_transforms
)

val_dataset = datasets.ImageFolder(
    root=VAL_DIR,
    transform=val_transforms
)

class_names = train_dataset.classes
num_classes = len(class_names)

if class_names != val_dataset.classes:
    raise ValueError(
        "Train and Validation class names do not match!"
    )

print("\nTotal Classes:", num_classes)
print("Training Images:", len(train_dataset))
print("Validation Images:", len(val_dataset))

print("\nClass names:")

for index, name in enumerate(class_names):
    print(index, "-", name)


# ==========================================
# 6. DATA LOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)


# ==========================================
# 7. CLASS WEIGHTS
# ==========================================

print("\nCalculating class weights...")

class_counts = np.bincount(
    train_dataset.targets,
    minlength=num_classes
)

# Inverse square-root weighting helps reduce
# the effect of class imbalance without giving
# extremely large weights to very small classes.

class_weights = 1.0 / np.sqrt(
    np.maximum(class_counts, 1)
)

class_weights = class_weights / class_weights.mean()

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)


# ==========================================
# 8. LOAD EFFICIENTNET-B0
# ==========================================

print("\nLoading EfficientNet-B0...")

weights = models.EfficientNet_B0_Weights.DEFAULT

model = models.efficientnet_b0(
    weights=weights
)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    num_classes
)

model = model.to(device)

print("EfficientNet-B0 loaded successfully!")


# ==========================================
# 9. LOSS, OPTIMIZER AND SCHEDULER
# ==========================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1
)

use_amp = (device.type == "cuda")

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_amp
)


# ==========================================
# 10. TRAINING VARIABLES
# ==========================================

best_val_accuracy = 0.0
best_val_loss = float("inf")

best_model_weights = copy.deepcopy(
    model.state_dict()
)

early_stop_counter = 0

history = []


# ==========================================
# 11. TRAINING LOOP
# ==========================================

print("\n===================================")
print("          TRAINING STARTED")
print("===================================")

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    # ------------------------------
    # TRAINING
    # ------------------------------

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    train_progress = tqdm(
        train_loader,
        desc="Training"
    )

    for images, labels in train_progress:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        batch_size = labels.size(0)

        train_loss += loss.item() * batch_size

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += batch_size

        train_progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    train_loss = train_loss / train_total

    train_accuracy = (
        train_correct / train_total
    ) * 100


    # ------------------------------
    # VALIDATION
    # ------------------------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        val_progress = tqdm(
            val_loader,
            desc="Validation"
        )

        for images, labels in val_progress:

            images = images.to(device)
            labels = labels.to(device)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=use_amp
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            batch_size = labels.size(0)

            val_loss += loss.item() * batch_size

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += batch_size

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    val_loss = val_loss / val_total

    val_accuracy = (
        val_correct / val_total
    ) * 100

    scheduler.step(val_loss)


    # ------------------------------
    # PRINT RESULTS
    # ------------------------------

    print("\n---------- EPOCH RESULTS ----------")

    print(f"Train Loss:     {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")

    print(f"Val Loss:       {val_loss:.4f}")
    print(f"Val Accuracy:   {val_accuracy:.2f}%")

    print(
        "Learning Rate:",
        optimizer.param_groups[0]["lr"]
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })


    # ------------------------------
    # SAVE BEST MODEL
    # ------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_val_loss = val_loss

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        early_stop_counter = 0

        model_path = os.path.join(
            OUTPUT_DIR,
            "best_cropcare_model.pth"
        )

        torch.save({
            "model_state_dict": best_model_weights,
            "class_names": class_names,
            "num_classes": num_classes,
            "image_size": IMAGE_SIZE,
            "architecture": "EfficientNet-B0"
        }, model_path)

        print("\nBest model saved!")

    else:

        early_stop_counter += 1

        print(
            "No improvement:",
            early_stop_counter,
            "/",
            PATIENCE
        )


    # ------------------------------
    # EARLY STOPPING
    # ------------------------------

    if early_stop_counter >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


# ==========================================
# 12. LOAD BEST MODEL
# ==========================================

print("\nLoading best model weights...")

model.load_state_dict(best_model_weights)

model.eval()


# ==========================================
# 13. FINAL EVALUATION
# ==========================================

print("\n===================================")
print("        FINAL EVALUATION")
print("===================================")

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in tqdm(
        val_loader,
        desc="Final Evaluation"
    ):

        images = images.to(device)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_labels.extend(
            labels.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


# ==========================================
# 14. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

report_path = os.path.join(
    OUTPUT_DIR,
    "classification_report.csv"
)

report_df.to_csv(report_path)

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )
)


# ==========================================
# 15. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(num_classes))
)

plt.figure(figsize=(22, 20))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    xticks_rotation=90,
    cmap="Blues",
    values_format="d",
    ax=plt.gca(),
    colorbar=False
)

plt.title(
    "CropCare AI - EfficientNet-B0 Confusion Matrix"
)

plt.tight_layout()

confusion_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    confusion_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 16. SAVE TRAINING HISTORY
# ==========================================

history_df = pd.DataFrame(history)

history_path = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)


# ==========================================
# 17. SAVE CLASS NAMES
# ==========================================

class_names_path = os.path.join(
    OUTPUT_DIR,
    "class_names.json"
)

with open(
    class_names_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        class_names,
        file,
        indent=4
    )


# ==========================================
# 18. FINAL SUMMARY
# ==========================================

print("\n===================================")
print("       TRAINING COMPLETED")
print("===================================")

print("Architecture: EfficientNet-B0")

print("Total Classes:", num_classes)

print("Best Validation Accuracy:",
      f"{best_val_accuracy:.2f}%")

print("Best Validation Loss:",
      f"{best_val_loss:.4f}")

print("\nFiles saved inside:")

print(OUTPUT_DIR)

print("\n1. best_cropcare_model.pth")
print("2. classification_report.csv")
print("3. confusion_matrix.png")
print("4. training_history.csv")
print("5. class_names.json")

print("\nCropCare AI training finished!")
