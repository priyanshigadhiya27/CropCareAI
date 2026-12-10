
import os
import csv
import hashlib
from collections import defaultdict

DATASET_PATH = r"C:\CropCareAI\data\crop1"
OUTPUT_FILE = r"C:\CropCareAI\conflicting_duplicates.csv"

EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)

records = defaultdict(list)

for split in ["Train", "Validation"]:

    split_path = os.path.join(DATASET_PATH, split)
    print("Scanning:", split)

    for root, dirs, files in os.walk(split_path):

        for filename in files:

            if not filename.lower().endswith(EXTENSIONS):
                continue

            path = os.path.join(root, filename)
            class_name = os.path.relpath(
                root, split_path
            ).split(os.sep)[0]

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

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Hash",
        "Split",
        "Class",
        "Image Path"
    ])

    conflict_count = 0

    for image_hash, group in records.items():

        classes = {item["class"] for item in group}

        if len(classes) > 1:

            conflict_count += 1

            for item in group:
                writer.writerow([
                    image_hash,
                    item["split"],
                    item["class"],
                    item["path"]
                ])

print("\nConflicting groups:", conflict_count)
print("Report saved at:", OUTPUT_FILE)
