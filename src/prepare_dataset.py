import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = r"datasets\raw\Alzheimer (Preprocessed Data)"
OUTPUT_PATH = "results"

CLASSES = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

records = []

print("Scanning MRI dataset...")

for category in CLASSES:
    category_path = os.path.join(DATASET_PATH, category)

    if not os.path.isdir(category_path):
        raise FileNotFoundError(f"Missing category folder: {category_path}")

    for filename in os.listdir(category_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            records.append({
                "image_path": os.path.join(category_path, filename),
                "label": category
            })

df = pd.DataFrame(records)

print("\nTotal images:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())

# Split: 70% training, 15% validation, 15% testing
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

os.makedirs(OUTPUT_PATH, exist_ok=True)

train_df.to_csv(os.path.join(OUTPUT_PATH, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUTPUT_PATH, "validation.csv"), index=False)
test_df.to_csv(os.path.join(OUTPUT_PATH, "test.csv"), index=False)

print("\nDATASET SPLIT SUMMARY")
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nTraining distribution:")
print(train_df["label"].value_counts())

print("\nValidation distribution:")
print(val_df["label"].value_counts())

print("\nTesting distribution:")
print(test_df["label"].value_counts())

print("\nDataset preparation completed.")
