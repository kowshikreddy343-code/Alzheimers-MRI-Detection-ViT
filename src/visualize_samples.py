import os
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = r"datasets\raw\Alzheimer (Preprocessed Data)"

categories = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

plt.figure(figsize=(12, 10))

for index, category in enumerate(categories):
    folder_path = os.path.join(DATASET_PATH, category)

    image_files = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    samples = random.sample(image_files, min(4, len(image_files)))

    for sample_index, filename in enumerate(samples):
        image_path = os.path.join(folder_path, filename)

        image = Image.open(image_path)

        plt.subplot(4, 4, index * 4 + sample_index + 1)
        plt.imshow(image, cmap="gray")
        plt.title(category)
        plt.axis("off")

plt.suptitle("Sample MRI Images - Four Categories", fontsize=16)
plt.tight_layout()

os.makedirs("results", exist_ok=True)
plt.savefig("results/mri_sample_visualization.png")

plt.show()