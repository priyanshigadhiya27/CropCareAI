
import os
import csv
import hashlib
from collections import defaultdict, Counter

CROP1 = r"C:\CropCareAI\data\crop1_cleaned_v2"
CROP2 = r"C:\Users\Admin\Downloads\crop-2\Crop Diseases"

OUTPUT = r"C:\CropCareAI\duplicate_label_analysis.csv"

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp",
              ".gif", ".tif", ".tiff", ".bmp")


def get_hash(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def scan(root, dataset):
    result = defaultdict(list)

    for folder, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith(EXTENSIONS):
                path = os.path.join(folder, name)
                try:
                    image_hash = get_hash(path)
                    relative = os.path.relpath(path, root)
                    parts = relative.split(os.sep)

                    if dataset == "Crop1":
                        class_name = parts[1]
                    else:
                        class_name = parts[0]

                    result[image_hash].append((class_name, path))
                except Exception as e:
                    print("Error:", path, e)

    return result


print("Scanning Crop 1...")
crop1 = scan(CROP1, "Crop1")

print("Scanning Crop 2...")
crop2 = scan(CROP2, "Crop2")

common = set(crop1) & set(crop2)

same_label = 0
different_label = 0
pair_counts = Counter()

with open(OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "SHA256", "Crop1_Class", "Crop2_Class",
        "Label_Status", "Crop1_Image", "Crop2_Image"
    ])

    for h in sorted(common):
        for class1, path1 in crop1[h]:
            for class2, path2 in crop2[h]:
                status = "SAME_LABEL" if class1 == class2 else "DIFFERENT_LABEL"

                if status == "SAME_LABEL":
                    same_label += 1
                else:
                    different_label += 1

                pair_counts[(class1, class2)] += 1

                writer.writerow([
                    h, class1, class2, status, path1, path2
                ])

print("\n========== LABEL ANALYSIS ==========")
print("Exact duplicate groups:", len(common))
print("Same folder-name pairs:", same_label)
print("Different folder-name pairs:", different_label)

print("\nMost common class pairs:")
for pair, count in pair_counts.most_common(30):
    print(f"{pair[0]}  <->  {pair[1]} : {count}")

print("\nFull report saved at:", OUTPUT)
