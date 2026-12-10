
import os
import torch
from torchvision import datasets

DATASET_PATH = r"C:\CropCareAI\data\crop1_cleaned_v2"

IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)

print("Checking GPU...")
print("GPU:", torch.cuda.get_device_name(0))

print("\nLoading training dataset...")

train_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH, "Train"),
    is_valid_file=lambda path: path.lower().endswith(IMAGE_EXTENSIONS)
)

print("Training images:", len(train_dataset))
print("Training classes:", len(train_dataset.classes))

print("\nLoading validation dataset...")

val_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH, "Validation"),
    is_valid_file=lambda path: path.lower().endswith(IMAGE_EXTENSIONS)
)

print("Validation images:", len(val_dataset))
print("Validation classes:", len(val_dataset.classes))

print("\nChecking class names...")

if train_dataset.classes == val_dataset.classes:
    print("SUCCESS: Both class lists match!")
else:
    print("ERROR: Class lists do not match!")

print("\nFirst 10 classes:")
for class_name in train_dataset.classes[:10]:
    print("-", class_name)

print("\nDataset loading test completed!")
