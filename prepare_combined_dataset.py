
import os
import csv
import hashlib
import random
import shutil
from pathlib import Path
from collections import defaultdict
from PIL import Image

# =====================================
# 1. DATASET PATHS
# =====================================

CROP1 = Path(r"C:\CropCareAI\data\crop1_cleaned_v2")
CROP2 = Path(r"C:\Users\Admin\Downloads\crop-2\Crop Diseases")

OUTPUT = Path(r"C:\CropCareAI\data\combined_v1")

RANDOM_SEED = 42

# ImageFolder supported formats
EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".ppm", ".pgm", ".tif", ".tiff"
)

# =====================================
# 2. VERIFIED CLASS MAPPING
# =====================================

CLASS_MAPPING = {
    "Corn___Common_Rust": "Common_Rust",
    "Corn___Gray_Leaf_Spot": "Gray_Leaf_Spot",
    "Corn___Healthy": "Healthy Maize",
    "Wheat___Healthy": "Healthy Wheat",
    "Wheat___Brown_Rust": "Wheat Brown leaf Rust",
    "Wheat___Yellow_Rust": "Wheat___Yellow_Rust",
}

# =====================================
# 3. HASH FUNCTION
# =====================================

def calculate_hash(path):
    sha = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


# =====================================
# 4. IMAGE VALIDATION
# =====================================

def valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


# =====================================
# 5. SCAN DATASET
# =====================================

def scan_dataset(root, dataset_name):
    records = []
    print(f"\nScanning {dataset_name}...")

    for folder, _, files in os.walk(root):
        for filename in files:

            path = Path(folder) / filename

            if path.suffix.lower() not in EXTENSIONS:
                continue

            relative = path.relative_to(root)

            if dataset_name == "Crop1":
                class_name = relative.parts[1]
            else:
                class_name = relative.parts[0]

            class_name = CLASS_MAPPING.get(
                class_name, class_name
            )

            if not valid_image(path):
                print("Invalid image skipped:", path)
                continue

            try:
                image_hash = calculate_hash(path)

                records.append({
                    "hash": image_hash,
                    "class": class_name,
                    "path": path,
                    "source": dataset_name
                })

            except Exception as error:
                print("Read error:", path, error)

    print(f"{dataset_name} valid images:", len(records))
    return records


# =====================================
# 6. CHECK PATHS
# =====================================

if not CROP1.is_dir() or not CROP2.is_dir():
    raise FileNotFoundError("Dataset folder not found.")

if OUTPUT.exists():
    raise FileExistsError(
        "Output folder already exists. "
        "Do not overwrite it. Check the folder first."
    )

# =====================================
# 7. SCAN BOTH DATASETS
# =====================================

records = []

records.extend(scan_dataset(CROP1, "Crop1"))
records.extend(scan_dataset(CROP2, "Crop2"))

# =====================================
# 8. REMOVE EXACT DUPLICATES
# =====================================

hash_groups = defaultdict(list)

for record in records:
    hash_groups[record["hash"]].append(record)

unique_records = []
conflicts = []

for image_hash, group in hash_groups.items():

    labels = {item["class"] for item in group}

    if len(labels) > 1:
        conflicts.extend(group)
        continue

    # Keep one copy of the exact image
    unique_records.append(group[0])

print("\n========== DATASET SUMMARY ==========")
print("Total valid files:", len(records))
print("Unique images:", len(unique_records))
print("Conflicting images excluded:", len(conflicts))

# =====================================
# 9. CLASS-WISE SPLIT
# =====================================

class_groups = defaultdict(list)

for record in unique_records:
    class_groups[record["class"]].append(record)

random.seed(RANDOM_SEED)

train_records = []
val_records = []

for class_name, images in sorted(class_groups.items()):

    random.shuffle(images)

    if len(images) >= 2:
        val_count = max(1, round(len(images) * 0.20))
        val_count = min(val_count, len(images) - 1)
    else:
        val_count = 0

    val_records.extend(images[:val_count])
    train_records.extend(images[val_count:])

print("\nTotal classes:", len(class_groups))
print("Train images:", len(train_records))
print("Validation images:", len(val_records))

# =====================================
# 10. CHECK AVAILABLE DISK SPACE
# =====================================

required_bytes = sum(
    item["path"].stat().st_size
    for item in unique_records
)

free_bytes = shutil.disk_usage(OUTPUT.parent).free

print("\nEstimated output size (GB):",
      round(required_bytes / (1024 ** 3), 2))

print("Available disk space (GB):",
      round(free_bytes / (1024 ** 3), 2))

if free_bytes < required_bytes + 1024**3:
    raise RuntimeError(
        "Not enough free disk space. "
        "No output dataset has been created."
    )

# =====================================
# 11. CREATE FINAL DATASET
# =====================================

manifest_path = OUTPUT / "dataset_manifest.csv"
conflict_path = OUTPUT / "label_conflicts.csv"

OUTPUT.mkdir(parents=True)

manifest_rows = []

def copy_images(items, split_name):

    for item in items:

        class_name = item["class"]

        destination_folder = OUTPUT / split_name / class_name
        destination_folder.mkdir(parents=True, exist_ok=True)

        extension = item["path"].suffix.lower()
        filename = item["hash"][:20] + extension

        destination = destination_folder / filename

        shutil.copy2(item["path"], destination)

        manifest_rows.append([
            split_name,
            class_name,
            item["source"],
            str(item["path"]),
            item["hash"]
        ])


print("\nCopying training images...")
copy_images(train_records, "Train")

print("\nCopying validation images...")
copy_images(val_records, "Validation")

# =====================================
# 12. SAVE MANIFEST
# =====================================

with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Split", "Class", "Source",
        "Original_Path", "SHA256"
    ])
    writer.writerows(manifest_rows)

# =====================================
# 13. SAVE CONFLICT REPORT
# =====================================

with open(conflict_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Class", "Source", "Original_Path", "SHA256"
    ])

    for item in conflicts:
        writer.writerow([
            item["class"],
            item["source"],
            str(item["path"]),
            item["hash"]
        ])

# =====================================
# 14. FINAL REPORT
# =====================================

print("\n========== FINAL DATASET ==========")
print("Classes:", len(class_groups))
print("Training images:", len(train_records))
print("Validation images:", len(val_records))
print("Total unique images:", len(unique_records))

print("\nDataset saved at:")
print(OUTPUT)

print("\nManifest saved at:")
print(manifest_path)

print("\nConflict report saved at:")
print(conflict_path)

print("\nDATASET PREPARATION COMPLETED!")
