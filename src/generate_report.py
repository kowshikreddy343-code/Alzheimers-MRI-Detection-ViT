import os
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION

# Create document
doc = Document()

# Page margins
section = doc.sections[0]
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
section.left_margin = Inches(0.8)
section.right_margin = Inches(0.8)

# Default font
styles = doc.styles
styles["Normal"].font.name = "Times New Roman"
styles["Normal"].font.size = Pt(11)

# Helper functions
def heading(text, level=1):
    doc.add_heading(text, level=level)

def paragraph(text):
    doc.add_paragraph(text)

def add_image(filename, caption):
    path = os.path.join("results", filename)

    if os.path.exists(path):
        doc.add_picture(path, width=Inches(5.8))
        p = doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

def add_table(headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"

    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = str(value)

    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)

# Title page
title = doc.add_heading(
    "ALZHEIMER'S DISEASE DETECTION USING BRAIN MRI IMAGES",
    0
)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

p = doc.add_paragraph(
    "A Vision Transformer Based Four-Class Classification Study"
)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph("\n\n")
p = doc.add_paragraph("RESEARCH PROJECT REPORT")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_page_break()

# Abstract
heading("ABSTRACT")
paragraph(
    "This project investigates the classification of Alzheimer's disease "
    "categories using preprocessed brain MRI images and a Vision Transformer "
    "(ViT) architecture. The dataset contains 6,400 grayscale MRI images "
    "distributed across four categories: Mild Demented, Moderate Demented, "
    "Non-Demented and Very Mild Demented. A pretrained ViT-Tiny model was "
    "used with transfer learning. Two training experiments were conducted: "
    "a baseline model using class-weighted loss and a second model using "
    "weighted random sampling. Their performance was evaluated using "
    "accuracy, balanced accuracy, precision, recall and macro F1-score. "
    "The balanced sampling experiment improved balanced accuracy, although "
    "overall accuracy decreased. The findings demonstrate the importance "
    "of handling class imbalance in MRI image classification."
)

# Introduction
heading("1. INTRODUCTION")
paragraph(
    "Alzheimer's disease is a progressive neurological disorder associated "
    "with cognitive decline and changes in brain structure. Magnetic "
    "Resonance Imaging (MRI) provides structural images of the brain that "
    "can be studied using computer vision techniques."
)
paragraph(
    "Deep learning provides methods for extracting patterns from medical "
    "images. This project investigates Vision Transformers, which use "
    "self-attention mechanisms to process image patches and learn "
    "relationships between different image regions."
)

# Objectives
heading("2. OBJECTIVES")
for item in [
    "Analyze a preprocessed Alzheimer's MRI image dataset.",
    "Study image quality and pixel intensity distributions.",
    "Perform statistical analysis of image intensity differences.",
    "Develop a four-class Vision Transformer classification model.",
    "Investigate class imbalance using weighted random sampling.",
    "Evaluate and compare both trained models."
]:
    doc.add_paragraph(item, style="List Bullet")

# Dataset
heading("3. DATASET DESCRIPTION")
paragraph(
    "The dataset used in this project is the Mendeley Alzheimer MRI "
    "Preprocessed Dataset. It contains 6,400 grayscale JPEG images, "
    "each with dimensions of 128 × 128 pixels."
)

add_table(
    ["Class", "Number of Images", "Percentage"],
    [
        ["Mild Demented", 896, "14%"],
        ["Moderate Demented", 64, "1%"],
        ["Non-Demented", 3200, "50%"],
        ["Very Mild Demented", 2240, "35%"],
        ["Total", 6400, "100%"]
    ]
)

add_image(
    "dataset_distribution.png",
    "Figure 1: Dataset class distribution"
)

paragraph(
    "The dataset exhibits significant class imbalance. Non-Demented "
    "images form the largest category, while Moderate Demented images "
    "represent only 1% of the dataset."
)

# Dataset analysis
heading("4. DATASET ANALYSIS")
heading("4.1 Image Inspection", 2)
paragraph(
    "All 6,400 images were inspected. The images were found to be "
    "128 × 128 pixels, JPEG format and grayscale."
)

heading("4.2 Duplicate Detection", 2)
paragraph(
    "An exact duplicate detection check was conducted. The project "
    "recorded 6,400 unique image files and no exact duplicate groups. "
    "This check does not rule out visually similar images or scans "
    "from the same patient."
)

heading("4.3 Image Quality Analysis", 2)
paragraph(
    "Automated quality checks classified all 6,400 images as normal "
    "according to the implemented image quality heuristics. This does "
    "not establish clinical image suitability."
)

heading("4.4 Pixel Intensity Analysis", 2)

add_table(
    ["Category", "Mean Intensity", "Standard Deviation"],
    [
        ["Mild Demented", 66.69, 79.71],
        ["Moderate Demented", 68.81, 82.16],
        ["Non-Demented", 73.52, 84.50],
        ["Very Mild Demented", 69.32, 81.43]
    ]
)

add_image(
    "intensity_distribution.png",
    "Figure 2: Pixel intensity distribution"
)

heading("4.5 Statistical Analysis", 2)
paragraph(
    "One-way ANOVA produced an F-statistic of 333.823 with p < 0.001. "
    "The Kruskal-Wallis test produced an H-statistic of 1020.1805 "
    "with p < 0.001. These findings indicate statistically significant "
    "differences in image-level mean intensity distributions between "
    "the categories. They do not establish diagnostic significance."
)

# Methodology
heading("5. METHODOLOGY")

heading("5.1 Dataset Splitting", 2)
add_table(
    ["Dataset", "Images", "Percentage"],
    [
        ["Training", 4480, "70%"],
        ["Validation", 960, "15%"],
        ["Testing", 960, "15%"]
    ]
)

paragraph(
    "Stratified splitting with random_state 42 was used to preserve "
    "class proportions across the three subsets."
)

heading("5.2 Image Preprocessing", 2)
for item in [
    "Resize images to 224 × 224 pixels.",
    "Convert grayscale images into three channels.",
    "Convert images into PyTorch tensors.",
    "Apply ImageNet normalization."
]:
    doc.add_paragraph(item, style="List Bullet")

heading("5.3 Vision Transformer Architecture", 2)
paragraph(
    "The model architecture used was vit_tiny_patch16_224 from the "
    "timm library. It is a pretrained Vision Transformer with a "
    "classification head configured for four output classes. "
    "The transformer backbone was frozen during the initial "
    "experiments, and the classification head was trained."
)

# Training experiments
heading("6. TRAINING EXPERIMENTS")

heading("6.1 Original ViT Model", 2)
paragraph(
    "The first experiment used class-weighted CrossEntropyLoss to "
    "address the imbalance between the four categories. The model "
    "was trained for five epochs with a batch size of eight."
)

heading("6.2 Balanced ViT Model", 2)
paragraph(
    "The second experiment used WeightedRandomSampler to increase "
    "the sampling frequency of minority classes. It was trained "
    "for five epochs with a batch size of eight."
)

# Evaluation
heading("7. MODEL EVALUATION")

heading("7.1 Overall Performance Comparison", 2)

add_table(
    ["Metric", "Original ViT", "Balanced ViT"],
    [
        ["Accuracy", "57.81%", "50.21%"],
        ["Balanced Accuracy", "41.97%", "53.55%"],
        ["Macro F1", "0.4065", "0.4063"]
    ]
)

add_image(
    "model_comparison.png",
    "Figure 3: Overall model comparison"
)

heading("7.2 Class-wise F1 Comparison", 2)

add_table(
    ["Category", "Original ViT", "Balanced ViT"],
    [
        ["Mild Demented", "0.44", "0.42"],
        ["Moderate Demented", "0.00", "0.15"],
        ["Non-Demented", "0.70", "0.62"],
        ["Very Mild Demented", "0.49", "0.44"]
    ]
)

add_image(
    "classwise_f1_score_comparison.png",
    "Figure 4: Class-wise F1-score comparison"
)

add_image(
    "classwise_precision_comparison.png",
    "Figure 5: Class-wise precision comparison"
)

add_image(
    "classwise_recall_comparison.png",
    "Figure 6: Class-wise recall comparison"
)

heading("7.3 Confusion Matrices", 2)

add_image(
    "confusion_matrix.png",
    "Figure 7: Original ViT confusion matrix"
)

add_image(
    "balanced_confusion_matrix.png",
    "Figure 8: Balanced ViT confusion matrix"
)

# Discussion
heading("8. RESULTS AND DISCUSSION")
paragraph(
    "The original ViT model achieved 57.81% test accuracy, 41.97% "
    "balanced accuracy and a macro F1-score of 0.4065."
)
paragraph(
    "The balanced ViT model achieved 50.21% test accuracy, 53.55% "
    "balanced accuracy and a macro F1-score of 0.4063."
)
paragraph(
    "Weighted sampling improved balanced accuracy by 11.58 percentage "
    "points. Moderate Demented recall increased from 0% to 67%. "
    "However, Moderate Demented precision was only 8%, indicating "
    "many false-positive predictions. The test set contained only "
    "nine Moderate Demented images."
)
paragraph(
    "The results show that improving minority-class recall does not "
    "necessarily improve overall accuracy or macro F1-score."
)

# Limitations
heading("9. LIMITATIONS")
for item in [
    "The dataset has severe class imbalance.",
    "Only 64 images belong to the Moderate Demented category.",
    "The models were trained using CPU hardware.",
    "Only the classification head was trained; the transformer backbone remained frozen.",
    "The image-level split may not prevent patient-level data leakage.",
    "Patient-level independence could not be verified from the available dataset information.",
    "The experiments do not establish clinical diagnostic performance."
]:
    doc.add_paragraph(item, style="List Bullet")

# Conclusion
heading("10. CONCLUSION")
paragraph(
    "This project implemented and evaluated a Vision Transformer-based "
    "approach for four-class classification of preprocessed Alzheimer's "
    "MRI images. Two training strategies were investigated. Weighted "
    "random sampling improved balanced accuracy and minority-class "
    "recall, while reducing overall accuracy. The results demonstrate "
    "the challenges associated with class imbalance in medical image "
    "classification."
)
paragraph(
    "The developed system should be considered an experimental research "
    "prototype. It is not a clinically validated diagnostic system and "
    "should not be used to make medical decisions."
)

# Future scope
heading("11. FUTURE SCOPE")
for item in [
    "Obtain a larger and more balanced MRI dataset.",
    "Perform patient-level dataset splitting.",
    "Investigate selective unfreezing of transformer layers.",
    "Explore systematic hyperparameter optimization.",
    "Conduct external validation using an independent dataset.",
    "Evaluate model calibration and uncertainty.",
    "Perform additional experiments with clinical collaboration."
]:
    doc.add_paragraph(item, style="List Bullet")

# References
heading("12. REFERENCES")
paragraph(
    "1. Dosovitskiy et al., An Image is Worth 16x16 Words: "
    "Transformers for Image Recognition at Scale, ICLR, 2021."
)
paragraph(
    "2. PyTorch Documentation: https://pytorch.org/docs/"
)
paragraph(
    "3. timm Documentation: https://huggingface.co/docs/timm/"
)
paragraph(
    "4. Mendeley Data: Alzheimer MRI Preprocessed Dataset."
)

# Save document
os.makedirs("documentation", exist_ok=True)

output_path = (
    "documentation/Alzheimer_MRI_Research_Report.docx"
)

doc.save(output_path)

print("\nResearch report generated successfully!")
print("Saved at:", output_path)