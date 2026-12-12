import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Evaluation results from both models
comparison = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Balanced Accuracy",
        "Macro F1 Score"
    ],
    "Original ViT": [
        0.5781,
        0.4197,
        0.4065
    ],
    "Balanced ViT": [
        0.5021,
        0.5355,
        0.4063
    ]
})

comparison["Improvement"] = (
    comparison["Balanced ViT"] -
    comparison["Original ViT"]
)

print("\n========== MODEL COMPARISON ==========\n")
print(comparison.to_string(index=False))

# Save comparison
comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

# Generate comparison graph
x = np.arange(len(comparison["Metric"]))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    comparison["Original ViT"],
    width,
    label="Original ViT"
)

plt.bar(
    x + width / 2,
    comparison["Balanced ViT"],
    width,
    label="Balanced ViT"
)

plt.xticks(x, comparison["Metric"], rotation=15)
plt.ylabel("Score")
plt.title("Original ViT vs Balanced ViT")
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300
)

plt.show()

print("\nComparison completed successfully.")