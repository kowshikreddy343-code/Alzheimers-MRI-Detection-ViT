import os
from PIL import Image
import pandas as pd

DATASET_PATH = r"datasets\raw\Alzheimer (Preprocessed Data)"

categories = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

image_data = []

for category in categories:
    folder_path = os.path.join(DATASET_PATH, category)

    for filename in os.listdir(folder_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(folder_path, filename)

            try:
                with Image.open(image_path) as img:
                    image_data.append({
                        "Category": category,
                        "Filename": filename,
                        "Width": img.width,
                        "Height": img.height,
                        "Format": img.format,
                        "Mode": img.mode
                    })

            except Exception as error:
                print("Error:", image_path, error)

df = pd.DataFrame(image_data)

print("\nMRI IMAGE INSPECTION")
print("--------------------")

print("\nTotal images inspected:", len(df))

print("\nImage dimensions:")
print(df.groupby(["Width", "Height"]).size())

print("\nImage formats:")
print(df["Format"].value_counts())

print("\nImage color modes:")
print(df["Mode"].value_counts())

os.makedirs("results", exist_ok=True)
df.to_csv("results/image_inspection.csv", index=False)

print("\nInspection completed successfully!")