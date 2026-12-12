import torch
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Class labels
CLASS_NAMES = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

CLASS_TO_IDX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}

# Image transformations for pretrained ViT
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class AlzheimerMRIDataset(Dataset):

    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image_path = self.data.iloc[index]["image_path"]
        label_name = self.data.iloc[index]["label"]

        image = Image.open(image_path).convert("L")

        if self.transform:
            image = self.transform(image)

        label = CLASS_TO_IDX[label_name]

        return image, label


# Load datasets
train_dataset = AlzheimerMRIDataset(
    "results/train.csv",
    image_transforms
)

val_dataset = AlzheimerMRIDataset(
    "results/validation.csv",
    image_transforms
)

test_dataset = AlzheimerMRIDataset(
    "results/test.csv",
    image_transforms
)

# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


if __name__ == "__main__":

    print("MRI DATA PREPROCESSING TEST")

    images, labels = next(iter(train_loader))

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_dataset))

    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)

    print("Class mapping:", CLASS_TO_IDX)

    print("\nPreprocessing completed successfully.")
    