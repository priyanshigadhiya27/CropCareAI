
import os
import hashlib
import csv
from collections import defaultdict

CROP1 = r"C:\CropCareAI\data\crop1_cleaned_v2"
CROP2 = r"C:\Users\Admin\Downloads\crop-2\Crop Diseases"

OUTPUT = r"C:\CropCareAI\crop1_crop2_duplicates.csv"

EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)


def calculate_hash(filepath):
    sha256 = hashlib.sha256()

    with open(filepath, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def scan_dataset(root, dataset_name):
    hashes = defaultdict(list)

    print(f"\nScanning {dataset_name}...")

    for folder, _, files in os.walk(root):
        for filename in files:
            if filename.lower().endswith(EXTENSIONS):
                path = os.path.join(folder, filename)

                try:
                    image_hash = calculate_hash(path)
                    hashes[image_hash].append(path)
                except Exception as error:
                    print("Error:", path, error)

    print(f"{dataset_name} unique hash groups: {len(hashes)}")
    return hashes


if not os.path.isdir(CROP1) or not os.path.isdir(CROP2):
    raise FileNotFoundError("Dataset folder not found. Check the paths.")

crop1_hashes = scan_dataset(CROP1, "Crop 1")
crop2_hashes = scan_dataset(CROP2, "Crop 2")

common_hashes = set(crop1_hashes) & set(crop2_hashes)

print("\n========== DUPLICATE REPORT ==========")
print("Exact duplicate groups:", len(common_hashes))

with open(OUTPUT, "w", newline="", encoding="utf-8-sig") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["SHA256", "Crop1_Image", "Crop2_Image"])

    for image_hash in sorted(common_hashes):
        for path1 in crop1_hashes[image_hash]:
            for path2 in crop2_hashes[image_hash]:
                writer.writerow([image_hash, path1, path2])

print("Report saved at:", OUTPUT)
print("\nDuplicate checking completed!")
