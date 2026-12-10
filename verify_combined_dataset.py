
from pathlib import Path
from collections import Counter
from torchvision.datasets import ImageFolder

root = Path(r"C:\CropCareAI\data\combined_v1")

train = ImageFolder(root / "Train")
val = ImageFolder(root / "Validation")

print("========== DATASET VERIFICATION ==========")

print("Train images:", len(train))
print("Validation images:", len(val))

print("Train classes:", len(train.classes))
print("Validation classes:", len(val.classes))

print("\nChecking class names...")

if train.classes == val.classes:
    print("SUCCESS: Class names match!")
else:
    print("ERROR: Class names do not match!")

train_counts = Counter(train.targets)
val_counts = Counter(val.targets)

print("\n========== CLASS DISTRIBUTION ==========")

for index, class_name in enumerate(train.classes):
    print(
        f"{class_name}: "
        f"Train={train_counts[index]}, "
        f"Validation={val_counts[index]}"
    )

print("\n========== FINAL CHECK ==========")

if len(train.classes) == 53 and train.classes == val.classes:
    print("DATASET READY FOR TRAINING!")
else:
    print("PLEASE CHECK DATASET!")
