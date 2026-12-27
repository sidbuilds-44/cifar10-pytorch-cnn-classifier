# CIFAR-10 Image Classification (PyTorch CNN)

A PyTorch computer vision notebook that trains a custom 3-stage Convolutional Neural Network (CNN) on **CIFAR-10** and evaluates it on the official test split, reaching **75.23% test accuracy**.

## Dataset
- **Source:** `torchvision.datasets.CIFAR10` (auto-downloaded to `./data`)
- **Classes (10):** Natural RGB images across 10 object categories (32×32 resolution)
- **Transforms:** `ToTensor()` followed by `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`
- **DataLoaders:** `batch_size=64` (`shuffle=True` for training, sequential for testing)

## Model Architecture
- **Convolutional Backbone:**
  - `Conv2d(3, 32, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)`
  - `Conv2d(32, 64, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)`
  - `Conv2d(64, 128, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)`
- **Classifier Head:** Flatten (`4 * 4 * 128` = `2048`) → `Linear(2048, 256)` → `ReLU` → `Linear(256, 10)`

## Training & Evaluation
- **Loss & Optimizer:** `CrossEntropyLoss` with `Adam`
- **Epochs:** 10 epochs (training cell output is unexecuted/cleared in the notebook snapshot)
- **Test Accuracy:** `75.23%` (`75.22999999999999%` evaluated under `torch.no_grad()` and `model.eval()`)

## Project Structure
```text
├── notebooks/
│   └── cifar10_cnn.ipynb
├── data/
│   └── cifar-10-batches-py/
├── requirements.txt
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt
jupyter notebook notebooks/cifar10_cnn.ipynb
```
