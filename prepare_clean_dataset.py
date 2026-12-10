
import os
import csv
import hashlib
import random
import shutil
from collections import defaultdict

SOURCE = r"C:\CropCareAI\data\crop1"
OUTPUT = r"C:\CropCareAI\data\crop1_cleaned_v2"
random.seed(42)

EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)

if os.path.exists(OUTPUT):
    print("Output folder already exists. Stopping to protect existing data.")
    raise SystemExit

groups = defaultdict(list)

# Step 1: Scan and hash all images
for split in ["Train", "Validation"]:
    split_path = os.path.join(SOURCE, split)
    print("Scanning:", split)

    for root, dirs, files in os.walk(split_path):
        for filename in files:
            if not filename.lower().endswith(EXTENSIONS):
                continue

            path = os.path.join(root, filename)

            class_name = os.path.relpath(
                root, split_path
            ).split(os.sep)[0]
            if class_name == "Wheat Brown leaf rust":
             class_name = "Wheat Brown leaf Rust"

            sha = hashlib.sha256()

            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    sha.update(chunk)

            groups[sha.hexdigest()].append({
                "class": class_name,
                "path": path
            })

# Step 2: Separate conflicts and unique images
unique_images = defaultdict(list)
conflicts = []

for image_hash, records in groups.items():
    classes = {r["class"] for r in records}

    if len(classes) > 1:
        conflicts.append({
            "hash": image_hash,
            "records": records
        })
    else:
        unique_images[records[0]["class"]].append(
            (image_hash, records[0]["path"])
        )

# Step 3: Create separate cleaned dataset
os.makedirs(OUTPUT)

for split in ["Train", "Validation"]:
    os.makedirs(os.path.join(OUTPUT, split))

summary = []

for class_name, images in sorted(unique_images.items()):
    random.shuffle(images)

    total = len(images)

    if total == 1:
        train_images = images
        val_images = []
    else:
        val_count = max(1, round(total * 0.20))
        val_count = min(val_count, total - 1)

        train_images = images[val_count:]
        val_images = images[:val_count]

    for split, selected in [
        ("Train", train_images),
        ("Validation", val_images)
    ]:
        class_folder = os.path.join(
            OUTPUT, split, class_name
        )
        os.makedirs(class_folder, exist_ok=True)

        for image_hash, source_path in selected:
            extension = os.path.splitext(source_path)[1].lower()
            destination = os.path.join(
                class_folder, image_hash[:16] + extension
            )
            shutil.copy2(source_path, destination)

    summary.append({
        "Class": class_name,
        "Total Unique": total,
        "Train": len(train_images),
        "Validation": len(val_images)
    })

# Step 4: Save reports
with open(
    os.path.join(OUTPUT, "class_summary.csv"),
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=["Class", "Total Unique", "Train", "Validation"]
    )
    writer.writeheader()
    writer.writerows(summary)

with open(
    os.path.join(OUTPUT, "conflicting_images.csv"),
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)
    writer.writerow(["Hash", "Class", "Image Path"])

    for group in conflicts:
        for record in group["records"]:
            writer.writerow([
                group["hash"],
                record["class"],
                record["path"]
            ])

print("\n========== CLEANING REPORT ==========")
print("Unique image groups:", sum(len(v) for v in unique_images.values()))
print("Conflicting groups excluded:", len(conflicts))
print("Classes:", len(unique_images))
print("Cleaned dataset:", OUTPUT)
print("Summary saved: class_summary.csv")
print("Conflicts saved: conflicting_images.csv")
print("\nDataset preparation completed!")
