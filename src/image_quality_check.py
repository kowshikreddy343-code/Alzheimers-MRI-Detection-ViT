import os
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

DATASET_PATH = Path("datasets/raw/Alzheimer (Preprocessed Data)")
RESULTS_PATH = Path("results")

quality_results = []

print("MRI IMAGE QUALITY CHECK")
print("-----------------------")

for category in os.listdir(DATASET_PATH):
    category_path = DATASET_PATH / category

    if not category_path.is_dir():
        continue

    for image_file in category_path.iterdir():
        try:
            with Image.open(image_file) as img:
                img = img.convert("L")
                pixels = np.array(img)

                mean_intensity = np.mean(pixels)
                std_intensity = np.std(pixels)
                black_percentage = np.mean(pixels == 0) * 100
                white_percentage = np.mean(pixels == 255) * 100

                if std_intensity < 5:
                    quality = "Very Low Contrast"
                elif mean_intensity < 5 or mean_intensity > 250:
                    quality = "Nearly Blank"
                else:
                    quality = "Normal"

                quality_results.append({
                    "Category": category,
                    "Image": image_file.name,
                    "Mean Intensity": round(mean_intensity, 2),
                    "Standard Deviation": round(std_intensity, 2),
                    "Black Pixels (%)": round(black_percentage, 2),
                    "White Pixels (%)": round(white_percentage, 2),
                    "Quality": quality
                })

        except Exception as e:
            quality_results.append({
                "Category": category,
                "Image": image_file.name,
                "Quality": "Corrupted",
                "Error": str(e)
            })

df = pd.DataFrame(quality_results)

df.to_csv(RESULTS_PATH / "image_quality_report.csv", index=False)

print("\nQUALITY CHECK SUMMARY")
print("---------------------")
print(df["Quality"].value_counts())

print("\nImages checked:", len(df))
print("\nQuality report saved in results/image_quality_report.csv")