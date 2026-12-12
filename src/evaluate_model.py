import torch
import timm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

from data_preprocessing import test_loader, CLASS_NAMES

DEVICE = torch.device("cpu")
MODEL_NAME = "vit_tiny_patch16_224"

print("Loading trained ViT model...")

model = timm.create_model(
    MODEL_NAME,
    pretrained=False,
    num_classes=4
)

model.load_state_dict(
    torch.load(
     "outputs/vit_tiny_balanced_best.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.to(DEVICE)
model.eval()

actual_labels = []
predicted_labels = []

print("\nEvaluating test dataset...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predictions.cpu().numpy())

# Metrics
accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

balanced_accuracy = balanced_accuracy_score(
    actual_labels,
    predicted_labels
)

macro_f1 = f1_score(
    actual_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

print("\nTEST RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Balanced Accuracy:", round(balanced_accuracy * 100, 2), "%")
print("Macro F1 Score:", round(macro_f1, 4))

print("\nCLASSIFICATION REPORT")

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=[0, 1, 2, 3],
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)

# Save classification report
with open("results/balanced_classification_report.txt", "w") as file:
    file.write(report)

# Confusion matrix
cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1, 2, 3]
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("ViT Alzheimer MRI - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
   "results/balanced_confusion_matrix.png",
    dpi=300
)

plt.show()

# Save numerical metrics
metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Balanced Accuracy",
        "Macro F1 Score"
    ],
    "Value": [
        accuracy,
        balanced_accuracy,
        macro_f1
    ]
})

metrics.to_csv(
    "results/balanced_test_metrics.csv",
    index=False
)


print("\nEvaluation completed successfully.")
print("Results saved in the results folder.")