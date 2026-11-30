# CNN Baselines for Facial Affect Recognition

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logoColor=white&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logoColor=white&logo=pytorch)](https://pytorch.org/)
[![torchvision](https://img.shields.io/badge/torchvision-EE4C2C?style=flat&logoColor=white&logo=pytorch)](https://pytorch.org/vision/stable/index.html)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logoColor=white&logo=scikitlearn)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logoColor=white&logo=numpy)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logoColor=white&logo=pandas)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logoColor=white)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=flat&logoColor=white)](https://seaborn.pydata.org/)

Multi-task CNNs for facial affect recognition: a single shared backbone that jointly predicts a **categorical facial expression** (8 classes) and **continuous valence/arousal** values. Four backbones — **ResNet18, EfficientNet-B0, VGG16, MobileNetV2** — are trained and compared under the same multi-task setup.

## How it works

Each model uses one pretrained CNN backbone with two task-specific heads: a linear classifier for expression and a linear regressor for valence/arousal.

```mermaid
flowchart LR
    A[Input image<br/>224x224] --> B[CNN Backbone<br/>ResNet18 / EfficientNet-B0<br/>VGG16 / MobileNetV2]
    B --> C[Shared feature vector]
    C --> D[Classification head<br/>nn.Linear -> 8 classes]
    C --> E[Regression head<br/>nn.Linear -> valence, arousal]
    D --> F[Expression label]
    E --> G[Valence / Arousal score]
```

Training jointly optimizes a weighted sum of classification loss and regression loss (fixed weighting, α = 0.5).

## Tech stack

- Python 3.12, PyTorch >= 2.0, torchvision
- scikit-learn, numpy, pandas
- matplotlib, seaborn, tqdm
- Developed and run on Google Colab (Tesla T4 GPU)

## Dataset

- ~3999 matched samples of `(image, expression_label, valence, arousal)`
- Images resized to 224×224 and normalized
- Split: 70% train / 15% validation / 15% test
- Dataset files (`.npy` and images) are **not included** in this repository

## Installation

```bash
git clone https://github.com/AlizaSaadi/EmotionDetector_CNN.git
cd EmotionDetector_CNN
pip install torch torchvision scikit-learn matplotlib seaborn tqdm
```

## Usage

Open [`emotion_detector_cnn.ipynb`](emotion_detector_cnn.ipynb) in Jupyter or Google Colab (GPU recommended). The notebook is organized into modular cells for:

- Dataset loading (`AffectDataset`)
- Model definition (`MultiTaskCNN`, selectable backbone)
- Training loop
- Evaluation with full metrics
- Visualization & analysis

Pretrained weights for two of the four backbones are included:
- [`multitask_efficientnet_b0.pth`](multitask_efficientnet_b0.pth)
- [`multitask_mobilenet_v2.pth`](multitask_mobilenet_v2.pth)

A full write-up of the model comparison is in [`CNN_Model_Comparison_Report.pdf`](CNN_Model_Comparison_Report.pdf).

## Project structure

```
.
├── emotion_detector_cnn.ipynb      # dataset, model, training, evaluation
├── CNN_Model_Comparison_Report.pdf # full write-up and analysis
├── multitask_efficientnet_b0.pth   # trained weights
├── multitask_mobilenet_v2.pth      # trained weights
└── LICENSE
```

## Results

Training was limited to 10 epochs due to Colab GPU constraints.

| Backbone | Strongest at |
|---|---|
| VGG16 | Best classification metrics (Accuracy / F1 / AUC) |
| MobileNetV2 | Best regression performance (RMSE, CORR, CCC) |
| ResNet18 / EfficientNet-B0 | Comparable performance across both tasks |

See `CNN_Model_Comparison_Report.pdf` for full metrics and discussion.

## Notes

- Loss weighting between classification and regression is fixed at α = 0.5; tuning this is future work.
- Krippendorff's Alpha is approximated with a nominal variant.
- Longer training runs and stronger augmentation would likely improve results further.

## License

MIT — see [LICENSE](LICENSE).
