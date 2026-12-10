

import os
from PIL import Image

DATASET_PATH = r"C:\CropCareAI\data\crop1"

VALID_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".webp",
    ".gif", ".tif", ".tiff", ".bmp"
)

total_images = 0
valid_images = 0
corrupt_images = []
image_modes = {}
image_sizes = {}

for split in ["Train", "Validation"]:

    split_path = os.path.join(DATASET_PATH, split)

    print(f"\nChecking {split}...")

    for root, dirs, files in os.walk(split_path):

        for filename in files:

            if not filename.lower().endswith(VALID_EXTENSIONS):
                continue

            image_path = os.path.join(root, filename)
            total_images += 1

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:

                    valid_images += 1

                    image_modes[img.mode] = (
                        image_modes.get(img.mode, 0) + 1
                    )

                    image_sizes[img.size] = (
                        image_sizes.get(img.size, 0) + 1
                    )

            except Exception as error:
                corrupt_images.append(image_path)

print("\n========== FINAL DATASET REPORT ==========")
print("Total images:", total_images)
print("Valid images:", valid_images)
print("Corrupt images:", len(corrupt_images))

print("\nImage modes:")
for mode, count in image_modes.items():
    print(mode, ":", count)

print("\nTop 10 image dimensions:")
for size, count in sorted(
    image_sizes.items(),
    key=lambda item: item[1],
    reverse=True
)[:10]:
    print(size, ":", count)

if corrupt_images:
    print("\nCorrupt image paths:")
    for path in corrupt_images[:20]:
        print(path)
