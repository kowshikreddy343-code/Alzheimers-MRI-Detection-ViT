import os
import torch
import torch.nn as nn
import timm
import pandas as pd

from torch.optim import AdamW
from sklearn.utils.class_weight import compute_class_weight

from data_preprocessing import (
    train_loader,
    val_loader,
    CLASS_NAMES
)

# Configuration
MODEL_NAME = "vit_tiny_patch16_224"
NUM_CLASSES = 4
EPOCHS = 5
LEARNING_RATE = 1e-4
DEVICE = torch.device("cpu")

os.makedirs("outputs", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("Loading pretrained Vision Transformer...")

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=NUM_CLASSES
)

model.to(DEVICE)

# Freeze the complete transformer backbone
for parameter in model.parameters():
    parameter.requires_grad = False

# Unfreeze classification head
for parameter in model.head.parameters():
    parameter.requires_grad = True

# Calculate class weights
train_df = pd.read_csv("results/train.csv")
import numpy as np
import numpy as np

import numpy as np

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=train_df["label"].map({
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }).values
)


class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

print("\nMODEL CONFIGURATION")
print("Architecture:", MODEL_NAME)
print("Device:", DEVICE)
print("Epochs:", EPOCHS)
print("Batch size:", train_loader.batch_size)
print("Class weights:", class_weights.tolist())

history = []

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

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

    train_loss = total_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    # Validation
    model.eval()

    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= len(val_loader)
    val_accuracy = 100 * val_correct / val_total

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy
    })

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    torch.save(
        model.state_dict(),
        "outputs/vit_tiny_checkpoint.pth"
    )

# Save training history
pd.DataFrame(history).to_csv(
    "results/training_history.csv",
    index=False
)

print("\nTraining completed.")
print("Model saved: outputs/vit_tiny_checkpoint.pth")
print("History saved: results/training_history.csv")
