
import os
import hashlib
from collections import defaultdict

DATASET_PATH = r"C:\CropCareAI\data\crop1"

EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)

records = defaultdict(list)

for split in ["Train", "Validation"]:
    split_path = os.path.join(DATASET_PATH, split)

    print(f"Scanning {split}...")

    for root, dirs, files in os.walk(split_path):
        for filename in files:
            if not filename.lower().endswith(EXTENSIONS):
                continue

            path = os.path.join(root, filename)
            class_name = os.path.basename(root)

            sha = hashlib.sha256()

            with open(path, "rb") as f:
                for chunk in iter(
                    lambda: f.read(1024 * 1024), b""
                ):
                    sha.update(chunk)

            records[sha.hexdigest()].append({
                "split": split,
                "class": class_name,
                "path": path
            })

cross_split = 0
same_class = 0
different_class = 0
train_only = 0
validation_only = 0

for group in records.values():
    splits = {item["split"] for item in group}
    classes = {item["class"] for item in group}

    if len(splits) == 2:
        cross_split += 1

        if len(classes) == 1:
            same_class += 1
        else:
            different_class += 1

    elif "Train" in splits:
        train_only += 1

    else:
        validation_only += 1

print("\n========== DETAILED DUPLICATE REPORT ==========")
print("Unique hashes:", len(records))
print("Train + Validation duplicate groups:", cross_split)
print("Same class duplicate groups:", same_class)
print("Different class duplicate groups:", different_class)
print("Train-only groups:", train_only)
print("Validation-only groups:", validation_only)
