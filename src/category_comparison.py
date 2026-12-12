import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_PATH = Path("results")

# Load previously generated analysis reports
intensity = pd.read_csv(RESULTS_PATH / "intensity_details.csv")
quality = pd.read_csv(RESULTS_PATH / "image_quality_report.csv")

print("CATEGORY-WISE COMPARISON")
print("-----------------------")

# Compare pixel intensity statistics
comparison = intensity.groupby("Category").agg({
    "Mean Intensity": "mean",
    "Standard Deviation": "mean"
}).round(2)

print("\nPixel Intensity Comparison:")
print(comparison)

# Count image quality labels by category
quality_comparison = pd.crosstab(
    quality["Category"],
    quality["Quality"]
)

print("\nImage Quality Comparison:")
print(quality_comparison)

# Save comparison tables
comparison.to_csv(RESULTS_PATH / "category_intensity_comparison.csv")
quality_comparison.to_csv(RESULTS_PATH / "category_quality_comparison.csv")

# Plot mean intensity by category
comparison["Mean Intensity"].plot(
    kind="bar",
    figsize=(9, 5),
    title="Average Pixel Intensity by Alzheimer Category"
)

plt.ylabel("Mean Pixel Intensity")
plt.xlabel("Alzheimer Category")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(RESULTS_PATH / "category_intensity_comparison.png")
plt.close()

print("\nComparison completed successfully!")
print("Results saved in the results folder.")