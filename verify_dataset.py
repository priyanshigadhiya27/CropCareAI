
import os
from collections import Counter

DATASET_PATH = r"C:\CropCareAI\data\crop1_cleaned_v2"

extensions = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)

for split in ["Train", "Validation"]:

    split_path = os.path.join(DATASET_PATH, split)
    counts = Counter()

    for root, dirs, files in os.walk(split_path):
        for filename in files:

            if filename.lower().endswith(extensions):
                class_name = os.path.relpath(
                    root, split_path
                ).split(os.sep)[0]

                counts[class_name] += 1

    print("\n==========", split, "==========")
    print("Total images:", sum(counts.values()))
    print("Total classes:", len(counts))

print("\nVerification completed!")

