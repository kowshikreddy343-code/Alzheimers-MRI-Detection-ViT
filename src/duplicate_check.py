import os
import hashlib
from collections import defaultdict

DATASET_PATH = r"datasets\raw\Alzheimer (Preprocessed Data)"

categories = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

hash_groups = defaultdict(list)
total_images = 0

for category in categories:
    folder_path = os.path.join(DATASET_PATH, category)

    for filename in os.listdir(folder_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            image_path = os.path.join(folder_path, filename)

            with open(image_path, "rb") as image_file:
                image_hash = hashlib.sha256(
                    image_file.read()
                ).hexdigest()

            hash_groups[image_hash].append((category, filename))
            total_images += 1

duplicates = {
    image_hash: files
    for image_hash, files in hash_groups.items()
    if len(files) > 1
}

cross_class_duplicates = 0

for files in duplicates.values():
    categories_found = {category for category, filename in files}

    if len(categories_found) > 1:
        cross_class_duplicates += 1

report_lines = [
    "DUPLICATE MRI IMAGE ANALYSIS",
    "----------------------------",
    f"Total images checked: {total_images}",
    f"Unique image files: {len(hash_groups)}",
    f"Duplicate image groups: {len(duplicates)}",
    f"Cross-category duplicate groups: {cross_class_duplicates}",
    "",
    "RESULT:",
]

if not duplicates:
    report_lines.append("No exact duplicate images detected.")
else:
    report_lines.append("Duplicate images detected:")

    for image_hash, files in duplicates.items():
        report_lines.append(f"\nHash: {image_hash}")

        for category, filename in files:
            report_lines.append(f"{category}: {filename}")

os.makedirs("results", exist_ok=True)

with open("results/duplicate_report.txt", "w", encoding="utf-8") as report:
    report.write("\n".join(report_lines))

print("\n".join(report_lines))
print("\nDuplicate report saved successfully!")