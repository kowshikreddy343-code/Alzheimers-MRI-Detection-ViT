import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = r"datasets\raw\Alzheimer (Preprocessed Data)"

categories = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

results = []

for category in categories:
    folder_path = os.path.join(DATASET_PATH, category)

    for filename in os.listdir(folder_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(folder_path, filename)

            with Image.open(image_path) as img:
                image_array = np.array(img.convert("L"))

            results.append({
                "Category": category,
                "Filename": filename,
                "Mean Intensity": np.mean(image_array),
                "Standard Deviation": np.std(image_array),
                "Minimum Intensity": np.min(image_array),
                "Maximum Intensity": np.max(image_array)
            })

df = pd.DataFrame(results)

print("\nMRI PIXEL INTENSITY ANALYSIS")
print("----------------------------")

print("\nCategory-wise intensity statistics:")

summary = df.groupby("Category").agg({
    "Mean Intensity": "mean",
    "Standard Deviation": "mean",
    "Minimum Intensity": "min",
    "Maximum Intensity": "max"
}).round(2)

print(summary)

os.makedirs("results", exist_ok=True)

df.to_csv("results/intensity_details.csv", index=False)
summary.to_csv("results/intensity_summary.csv")

# Plot mean intensity distribution
plt.figure(figsize=(10, 6))

for category in categories:
    category_data = df[df["Category"] == category]
    plt.hist(
        category_data["Mean Intensity"],
        bins=30,
        alpha=0.5,
        label=category
    )

plt.title("MRI Mean Pixel Intensity Distribution")
plt.xlabel("Mean Pixel Intensity")
plt.ylabel("Number of Images")
plt.legend()
plt.tight_layout()

plt.savefig("results/intensity_distribution.png")
plt.close()

print("\nIntensity analysis completed successfully!")
print("Results saved in the results folder.")