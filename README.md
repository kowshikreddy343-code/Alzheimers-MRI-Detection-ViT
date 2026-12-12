# Alzheimer's Disease Detection Using Brain MRI Images

### A Vision Transformer-Based Four-Class Classification Study

## 1. Project Overview

This project investigates Alzheimer's disease classification using preprocessed brain MRI images and a pretrained Vision Transformer (ViT-Tiny) model.

The system classifies MRI images into four categories:

- Mild Demented
- Moderate Demented
- Non-Demented
- Very Mild Demented

Two training experiments were conducted to investigate the effect of class imbalance.

**Important:** This is an experimental research prototype, not a clinically validated diagnostic system.

## 2. Dataset Information

Dataset: Mendeley Alzheimer MRI Preprocessed Dataset

Total images: 6,400

| Category | Images |
|---|---:|
| Mild Demented | 896 |
| Moderate Demented | 64 |
| Non-Demented | 3,200 |
| Very Mild Demented | 2,240 |
| Total | 6,400 |

Image format: JPEG  
Original image dimensions: 128 × 128  
Image type: Grayscale

## 3. Technologies Used

- Python
- PyTorch
- Torchvision
- Timm
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Pillow
- Python-docx
- Vision Transformer (ViT-Tiny)

## 4. Model Architecture

The project uses the pretrained `vit_tiny_patch16_224` architecture.

Transfer learning was implemented by freezing the transformer backbone and training the four-class classification head.

Two experiments were performed:

1. Original ViT using class-weighted CrossEntropyLoss.
2. Balanced ViT using WeightedRandomSampler.

## 5. Project Structure

```text
Alzheimers_MRI_Research/
│
├── analysis/
│
├── datasets/
│   └── raw/
│
├── documentation/
│   └── Alzheimer_MRI_Research_Report.docx
│
├── notebooks/
│
├── outputs/
│   ├── vit_tiny_checkpoint.pth
│   └── vit_tiny_balanced_best.pth
│
├── results/
│   ├── dataset_summary.csv
│   ├── dataset_distribution.png
│   ├── image_inspection.csv
│   ├── mri_sample_visualization.png
│   ├── intensity_summary.csv
│   ├── intensity_details.csv
│   ├── statistical_analysis_results.csv
│   ├── training_history.csv
│   ├── balanced_training_history.csv
│   ├── classification_report.txt
│   ├── balanced_classification_report.txt
│   ├── confusion_matrix.png
│   ├── balanced_confusion_matrix.png
│   └── model_comparison.csv
│
├── src/
│   ├── dataset_analysis.py
│   ├── image_inspection.py
│   ├── visualize_samples.py
│   ├── duplicate_check.py
│   ├── intensity_analysis.py
│   ├── image_quality_check.py
│   ├── category_comparison.py
│   ├── statistical_analysis.py
│   ├── vit_model_test.py
│   ├── prepare_dataset.py
│   ├── data_preprocessing.py
│   ├── train_vit.py
│   ├── evaluate_model.py
│   ├── train_vit_balanced.py
│   ├── compare_models.py
│   ├── classwise_comparison.py
│   └── generate_report.py
│
├── venv/
│
└── README.md
```

## 6. Installation

### Requirements

- Windows 10 or Windows 11
- Python
- VS Code
- Minimum 8 GB RAM recommended
- Internet connection for downloading pretrained model weights

### Create a virtual environment

```powershell
python -m venv venv
```

### Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install numpy pandas matplotlib seaborn pillow scikit-learn scipy torch torchvision timm python-docx
```

Note: The installed PyTorch build in the original experiments was CPU-only.

## 7. Execution

Run the Python scripts from the project root directory.

### Dataset analysis

```powershell
python .\src\dataset_analysis.py
python .\src\image_inspection.py
python .\src\visualize_samples.py
python .\src\duplicate_check.py
python .\src\intensity_analysis.py
python .\src\image_quality_check.py
python .\src\category_comparison.py
python .\src\statistical_analysis.py
```

### Dataset preparation

```powershell
python .\src\prepare_dataset.py
python .\src\data_preprocessing.py
```

### Model training

Original ViT:

```powershell
python .\src\train_vit.py
```

Balanced ViT:

```powershell
python .\src\train_vit_balanced.py
```

### Model evaluation

```powershell
python .\src\evaluate_model.py
```

### Model comparison

```powershell
python .\src\compare_models.py
python .\src\classwise_comparison.py
```

### Generate research report

```powershell
python .\src\generate