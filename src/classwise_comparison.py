import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Class names
classes = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]

# Original ViT results
original = {
    "Precision": [0.38, 0.00, 0.73, 0.49],
    "Recall":    [0.53, 0.00, 0.67, 0.48],
    "F1-Score":  [0.44, 0.00, 0.70, 0.49]
}

# Balanced ViT results
balanced = {
    "Precision": [0.37, 0.08, 0.74, 0.43],
    "Recall":    [0.48, 0.67, 0.54, 0.46],
    "F1-Score":  [0.42, 0.15, 0.62, 0.44]
}

# Generate comparison tables
for metric in ["Precision", "Recall", "F1-Score"]:

    comparison = pd.DataFrame({
        "Class": classes,
        "Original ViT": original[metric],
        "Balanced ViT": balanced[metric]
    })

    comparison["Difference"] = (
        comparison["Balanced ViT"] -
        comparison["Original ViT"]
    )

    print(f"\n===== {metric.upper()} COMPARISON =====")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        f"results/classwise_{metric.lower().replace('-', '_')}.csv",
        index=False
    )

# Generate three comparison graphs
for metric in ["Precision", "Recall", "F1-Score"]:

    x = np.arange(len(classes))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width/2,
        original[metric],
        width,
        label="Original ViT"
    )

    plt.bar(
        x + width/2,
        balanced[metric],
        width,
        label="Balanced ViT"
    )

    plt.xticks(x, classes, rotation=15)
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.title(f"Class-wise {metric} Comparison")
    plt.legend()
    plt.tight_layout()

    filename = metric.lower().replace("-", "_")

    plt.savefig(
        f"results/classwise_{filename}_comparison.png",
        dpi=300
    )

    plt.show()

print("\nClass-wise comparison completed successfully.")
print("All tables and graphs saved in results folder.")