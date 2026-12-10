
import os
from collections import Counter
from torchvision import datasets

DATASET_PATH = r"C:\CropCareAI\data\crop1_cleaned_v2"

extensions = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)

for split in ["Train", "Validation"]:

    path = os.path.join(DATASET_PATH, split)

    dataset = datasets.ImageFolder(
        path,
        is_valid_file=lambda p: p.lower().endswith(extensions)
    )

    counts = Counter(
        dataset.classes[label]
        for _, label in dataset.samples
    )

    print("\n==========", split, "==========")
    print("Total images:", len(dataset))
    print("Total classes:", len(dataset.classes))

    for class_name in dataset.classes:
        print(f"{class_name}: {counts[class_name]}")

print("\nDistribution verification completed!")
