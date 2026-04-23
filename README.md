# Room Type Classification for Avito

> Fine-tuning ResNet50 on a 20-class room type dataset from Avito using PyTorch Lightning, gradual layer unfreezing, and W&B experiment tracking. Outputs a submission CSV for the competition.

---

## Overview

A computer vision classification pipeline built for an Avito real estate image dataset. The task is to classify apartment room photos into **20 room types** (living room, kitchen, bathroom, etc.). The project implements a fine-tuned ResNet50 with a custom gradual unfreezing strategy, tracked via Weights & Biases.

---

## What's Inside

| Section | Description |
|---|---|
| 📁 Data Pipeline | Custom `RoomDataset` and `RoomTestDataset` classes with CSV-based label loading |
| 🔄 Augmentation | `RandomResizedCrop`, `ColorJitter`, `RandomHorizontalFlip`, `RandomRotation` |
| 🧠 Model | `FineTunedResNet` — ResNet50 with custom classifier head, wrapped in `LightningModule` |
| ❄️ Gradual Unfreezing | Configurable `unfreeze_epoch` and `unfreeze_layers` — backbone layers thaw mid-training |
| 📈 Metrics | Cross-Entropy loss, Accuracy, macro F1-score via `torchmetrics` |
| 📊 W&B Logging | Training curves (loss, accuracy, val F1) across multiple runs via `WandbLogger` |
| 📤 Submission | Generates `submission.csv` with predicted class labels for test images |

---

## Model Architecture

```
ResNet50 (pretrained on ImageNet)
    └── backbone: frozen initially → gradual unfreeze (layer4 → layer3 → layer2)
    └── classifier head: Linear(2048 → 512) → ReLU → Dropout → Linear(512 → 20)
```

**Gradual Unfreezing Strategy:**
Rather than unfreezing the entire backbone at once, layers are selectively thawed at a configurable epoch. This prevents catastrophic forgetting of ImageNet features while allowing domain adaptation.

---

## Training Config

```
NUM_CLASSES       20
Optimizer         SGD (lr=0.01)
Loss              CrossEntropyLoss
Metric            Macro F1-score
Framework         PyTorch Lightning
Experiment Track  Weights & Biases (project: avito_resnet_gradual_unfreeze)
Platform          Google Colab
```

**Augmentations (train):**
```python
RandomResizedCrop(224, scale=(0.6, 1.0))
RandomHorizontalFlip()
ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)
RandomRotation(15)
Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

---

## Dataset Structure

```
room_type/
├── train_df.csv              # image_id_ext, result (label)
├── val_df.csv
├── train_images/train_images/
├── val_images/val_images/
└── test_images/test_images/
```

---

## Stack

```
Python              3.x
PyTorch             torch, torchvision
PyTorch Lightning   LightningModule, Trainer, ModelCheckpoint
torchmetrics        F1Score
Weights & Biases    wandb, WandbLogger
pandas / numpy      data handling
matplotlib          visualization
Google Colab        training environment
```

---

## How to Run

**1. Install dependencies**
```bash
pip install torch torchvision pytorch-lightning torchmetrics wandb \
            pandas numpy matplotlib Pillow tqdm
```

**2. Mount Google Drive (Colab)**
```python
from google.colab import drive
drive.mount('/content/drive')
```

**3. Set up W&B**
```bash
wandb login
```

**4. Run the notebook**
```bash
jupyter notebook avito_flats_CV.ipynb
```

**5. Output**

Predictions are saved to `/content/submission.csv` with columns `image_id_ext` and `result`.

---

*Author: Anastasia Alexandrova · MIPT · 2025*
