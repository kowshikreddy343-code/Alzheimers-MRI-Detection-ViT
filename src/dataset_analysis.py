import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset location
DATASET_PATH = r"datasets\raw\Alzheimer (Preprocessed Data)"

# Categories
categories = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

# Count images in each category
data = []

for category in categories:
    folder_path = os.path.join(DATASET_PATH, category)

    image_count = len([
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    data.append({
        "Category": category,
        "Image Count": image_count
    })

# Create DataFrame
df = pd.DataFrame(data)

# Display results
print("\nALZHEIMER'S MRI DATASET ANALYSIS")
print("--------------------------------")
print(df)

print("\nTotal Images:", df["Image Count"].sum())

# Save results
os.makedirs("results", exist_ok=True)
df.to_csv("results/dataset_summary.csv", index=False)

# Create bar chart
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x="Category", y="Image Count")

plt.title("Alzheimer's MRI Dataset Distribution")
plt.xlabel("Alzheimer's Category")
plt.ylabel("Number of MRI Images")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("results/dataset_distribution.png")
plt.close()

print("\nAnalysis completed successfully!")
# Calculate class percentages
df["Percentage"] = (
    df["Image Count"] / df["Image Count"].sum()
) * 100

print("\nCLASS DISTRIBUTION")
print("------------------")
print(df[["Category", "Image Count", "Percentage"]].to_string(index=False))

# Check dataset imbalance
print("\nCLASS IMBALANCE ANALYSIS")
print("------------------------")

max_count = df["Image Count"].max()
min_count = df["Image Count"].min()

print("Largest class:", max_count)
print("Smallest class:", min_count)
print("Imbalance ratio:", round(max_count / min_count, 2))