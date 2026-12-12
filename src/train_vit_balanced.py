import os
import torch
import torch.nn as nn
import timm
import pandas as pd
import numpy as np

from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, balanced_accuracy_score

from data_preprocessing import (
    train_dataset,
    val_loader,
    CLASS_NAMES
)

# Configuration
MODEL_NAME = "vit_tiny_patch16_224"
NUM_CLASSES = 4
EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 1e-4

DEVICE = torch.device("cpu")

os.makedirs("outputs", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load training labels
train_df = pd.read_csv("results/train.csv")

class_to_idx = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

targets = train_df["label"].map(class_to_idx).values

# Calculate sampling weights
class_counts = np.bincount(
    targets,
    minlength=NUM_CLASSES
)

class_weights = 1.0 / class_counts

sample_weights = class_weights[targets]

sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(sample_weights),
    num_samples=len(sample_weights),
    replacement=True
)

# Create balanced training loader
balanced_train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

print("Loading pretrained Vision Transformer...")

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=NUM_CLASSES
)

model.to(DEVICE)

# Freeze transformer backbone
for parameter in model.parameters():
    parameter.requires_grad = False

# Train classification head
for parameter in model.head.parameters():
    parameter.requires_grad = True

criterion = nn.CrossEntropyLoss()

optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

best_macro_f1 = 0.0
history = []

print("\nBALANCED TRAINING CONFIGURATION")
print("Architecture:", MODEL_NAME)
print("Device:", DEVICE)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Original class counts:", class_counts.tolist())

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in balanced_train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / len(balanced_train_loader)
    train_accuracy = 100 * correct / total

    # Validation
    model.eval()

    val_predictions = []
    val_actual = []
    val_loss = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_predictions.extend(predictions.cpu().numpy())
            val_actual.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)

    macro_f1 = f1_score(
        val_actual,
        val_predictions,
        average="macro",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        val_actual,
        val_predictions
    )

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Macro F1: {macro_f1:.4f}")
    print(f"Validation Balanced Accuracy: {balanced_accuracy:.4f}")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_macro_f1": macro_f1,
        "validation_balanced_accuracy": balanced_accuracy
    })

    # Save best model based on validation Macro F1
    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1

        torch.save(
            model.state_dict(),
            "outputs/vit_tiny_balanced_best.pth"
        )

        print("Best model checkpoint updated.")

# Save training history
pd.DataFrame(history).to_csv(
    "results/balanced_training_history.csv",
    index=False
)

print("\nBalanced training completed.")
print("Best validation Macro F1:", round(best_macro_f1, 4))
print("Model: outputs/vit_tiny_balanced_best.pth")