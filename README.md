# SG-AFF-CNN: Symptom-Guided Adaptive Feature Fusion CNN for Plant Nutrient Deficiency Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange.svg)]()
[![Research](https://img.shields.io/badge/Research-Plant%20Nutrient%20Deficiency-green.svg)]()
[![Status](https://img.shields.io/badge/Status-Research%20Implementation-success.svg)]()

## Overview

This repository contains the implementation of **Symptom-Guided Adaptive Feature Fusion CNN (SG-AFF-CNN)**, a deep learning framework developed for automated plant nutrient deficiency detection and classification.

The proposed architecture integrates hierarchical feature extraction using ResNet50, Symptom-Guided Feature Refinement (SGFR), and Adaptive Multi-Level Feature Fusion (AMFF). The extracted representations are projected into a compact 256-dimensional feature space and evaluated using two classification approaches: CNN-Softmax and Randomized Extreme Learning Machine (RELM).

The framework is evaluated using two plant nutrient deficiency image datasets:

1. Maize Phosphorus Leaf Deficiency (MPLD) dataset.
2. Maize Nutrient Deficiency Dataset.

The objective is to improve the representation of visually similar nutrient-deficiency symptoms through hierarchical feature learning, attention-based refinement, and adaptive feature fusion.

## Research Architecture

The SG-AFF-CNN framework consists of the following components:

1. **Hierarchical Feature Extraction:** Pretrained ResNet50 extracts feature representations at multiple network levels.
2. **Symptom-Guided Feature Refinement (SGFR):** Channel and spatial attention mechanisms refine relevant feature responses.
3. **Adaptive Multi-Level Feature Fusion (AMFF):** Learns adaptive weights to combine hierarchical feature representations.
4. **Feature Projection:** Maps the fused representation into a compact 256-dimensional feature space.
5. **Dual Classification:** Evaluates the learned representation using CNN-Softmax and RELM classifiers.

### Architecture Workflow

Input Leaf Image → ResNet50 Hierarchical Feature Extraction → SGFR → AMFF → 256-Dimensional Feature Projection → CNN-Softmax / RELM → Nutrient Deficiency Classification.

## Datasets

### 1. Maize Phosphorus Leaf Deficiency (MPLD)

The MPLD dataset is used to evaluate nutrient-deficiency classification performance using three categories:

- Control
- Partial Phosphorus Deficiency
- Phosphorus Deficiency

Dataset DOI:

https://doi.org/10.5281/zenodo.10041514

### 2. Maize Nutrient Deficiency Dataset

The second dataset contains five categories:

- Healthy
- Magnesium Deficiency
- Nitrogen Deficiency
- Phosphorus Deficiency
- Potassium Deficiency

Dataset source:

https://doi.org/10.17632/34gb2gr7p2.1

**Note:** The datasets are not redistributed in this repository. Users should obtain them from their respective original sources and follow the applicable dataset terms and licences.

## Model Configuration

| Component | Configuration |
|---|---|
| Feature Extraction | ResNet50 |
| Attention Mechanism | Channel and Spatial Attention |
| Feature Refinement | SGFR |
| Feature Fusion | AMFF |
| Feature Projection | 256 dimensions |
| Classification 1 | CNN-Softmax |
| Classification 2 | RELM |
| RELM Hidden Neurons | 256 |
| RELM Activation | Tanh |
| RELM Regularisation | λ = 0.1 |
| Input Resolution | 224 × 224 |

## Repository Structure

```text
SG-AFF-CNN-Plant-Nutrient-Deficiency/
│
├── README.md
├── requirements.txt
├── LICENSE
│
├── models/
│   ├── resnet50_backbone.py
│   ├── sgfr_module.py
│   ├── amff_module.py
│   ├── feature_projection.py
│   └── sg_aff_cnn.py
│
├── classifiers/
│   ├── cnn_softmax.py
│   └── relm_classifier.py
│
├── training/
│   ├── train_mpld.py
│   ├── train_maize.py
│   └── training_utils.py
│
├── evaluation/
│   ├── evaluate.py
│   ├── calculate_metrics.py
│   └── cross_validation.py
│
├── visualization/
│   ├── plot_confusion_matrix.py
│   ├── plot_ablation.py
│   └── plot_performance.py
│
├── configs/
│   ├── mpld_config.json
│   └── maize_config.json
│
└── results/
    └── README.md
```

The structure represents the intended organisation of the implementation. File names should be adjusted to match the actual uploaded source files.

## Installation

### Requirements

- Python 3.10 or later
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/SG-AFF-CNN-Plant-Nutrient-Deficiency.git

cd SG-AFF-CNN-Plant-Nutrient-Deficiency
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Prepare the Datasets

Download the MPLD and Maize datasets from their original sources.

Organise the images according to the class labels and configure the corresponding dataset paths in the experiment configuration files.

### Step 4: Configure the Experiments

Update the dataset paths, model configuration, training parameters, and random seeds according to the experimental settings.

## Training and Evaluation

The implementation is organised into separate modules for feature extraction, feature refinement, adaptive fusion, classification, and evaluation.

The training scripts should be executed using the corresponding dataset configuration.

Example commands (adjust to the actual script filenames):

```bash
python training/train_mpld.py
```

```bash
python training/train_maize.py
```

Evaluation can be performed using:

```bash
python evaluation/evaluate.py
```

The evaluation module is intended to calculate:

- Classification Accuracy
- Macro-Precision
- Macro-Recall
- Macro-F1 Score
- Weighted-F1 Score

## Ablation Study

Four architectural configurations are considered to investigate the contributions of the proposed components.

| Variant | Architecture |
|---|---|
| A1 | ResNet50 |
| A2 | ResNet50 + SGFR |
| A3 | ResNet50 + AMFF |
| A4 | Full SG-AFF-CNN |

These configurations are used to examine the individual and combined contributions of symptom-guided feature refinement and adaptive multi-level feature fusion.

## Reproducibility

To facilitate reproducibility, the implementation documents the principal architectural configurations and classification settings.

The experimental workflow includes:

- Consistent image preprocessing and input resolution.
- Hierarchical feature extraction using ResNet50.
- SGFR-based feature refinement.
- AMFF-based hierarchical feature fusion.
- 256-dimensional feature projection.
- CNN-Softmax and RELM classification.
- Evaluation using classification metrics.
- Ablation experiments.
- Five
