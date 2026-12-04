# DLPytorch

A collection of deep learning projects built with [PyTorch](https://pytorch.org/). Each project is a Jupyter notebook that runs directly on **Google Colab**, with no local setup and no API key required.

These projects were developed while following an online deep learning course from **Warsh Academy** (in English), as part of my studies in Artificial Intelligence Engineering at **USTHB** (University of Science and Technology Houari Boumediene), Algeria.

## Table of Contents

- [Projects](#projects)
- [1. Dry Bean Classification (MLP)](#1-dry-bean-classification-mlp)
- [2. Lung and Colon Cancer Detection (CNN)](#2-lung-and-colon-cancer-detection-cnn)
- [3. Temperature Prediction (RNN)](#3-temperature-prediction-rnn)
- [Getting Started](#getting-started)
- [Requirements](#requirements)
- [Acknowledgements](#acknowledgements)
- [Author](#author)

## Projects

| # | Project | Model | Task | Notebook |
|---|---------|-------|------|----------|
| 1 | Dry Bean Classification | MLP | Multi-class classification (7 classes) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khaoula9794/DLPytorch/blob/main/dry_beans.ipynb) |
| 2 | Lung and Colon Cancer Detection | CNN | Image classification (5 classes) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khaoula9794/DLPytorch/blob/main/lung_colon_cancer.ipynb) |
| 3 | Temperature Prediction | RNN | Time-series regression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khaoula9794/DLPytorch/blob/main/temperature_rnn.ipynb) |

> Update the notebook file names in the badge links above to match the actual files in the repository.

---

## 1. Dry Bean Classification (MLP)

A classification model for seven registered varieties of dry beans, based on their form, shape, type and structure.

### Dataset

Images of 13,611 grains of 7 different registered dry beans were captured with a high-resolution camera. The images went through segmentation and feature extraction, producing 16 features per grain (10 useful features).

- **Source:** [Beans Classification on Kaggle](https://www.kaggle.com/datasets/josegarban/beans-classification)

### Architecture

| Layer | Size | Activation |
|-------------|------------|---------|
| Input       | 10 neurons | n/a     |
| input layer | 128        | ReLU    |
| Hidden 1    | 64         | ReLU    |
| Hidden 2    | 32         | ReLU    |
| Output      | 7          | Softmax |

The input size matches the number of features and the output size matches the 7 classes. Three hidden layers, each half the size of the previous one, give enough depth for this problem. ReLU introduces non-linearity in the hidden layers, and softmax is used at the output because this is a multi-class classification problem.

### Training setup

- **Loss function:** CrossEntropyLoss
- **Optimizer:** Adam
- **Learning rate:** 1e-3


### Results and lessons learned

- **What broke:** removing outliers increased the validation loss, because the outlier rule was too restrictive.
- **What I changed:** I kept all the samples. They were chosen according to market standards, so there is very little room for defective samples.
- **What I learned:** the lower and upper bounds for outliers must be set carefully, otherwise a large part of the relevant data gets removed.

---

## 2. Lung and Colon Cancer Detection (CNN)

A deep learning model that classifies histopathological images into 5 classes:

- `lung_n`: lung benign tissue (healthy)
- `lung_aca`: lung adenocarcinoma, cancer of gland-forming cells, usually in the outer parts of the lung
- `lung_scc`: lung squamous cell carcinoma, cancer of the flat cells lining the airways, strongly linked to smoking
- `colon_n`: colon benign tissue (healthy)
- `colon_aca`: colon adenocarcinoma, cancer of the colon lining's gland cells, the most common colon cancer type

### Dataset

The LC25000 dataset contains 25,000 augmented histopathological images, 5,000 per class. All images are 768 x 768 pixels in RGB format, generated from an original sample of HIPAA-compliant and validated sources.

- **Source:** [Lung and Colon Cancer Histopathological Images on Kaggle](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
- **Paper:** A. A. Borkowski et al., ["Lung and Colon Cancer Histopathological Image Dataset (LC25000)"](https://arxiv.org/abs/1912.12142), 2019.

### Target accuracy

The goal is to reach an accuracy similar to the one reported in [Convolution Neural Networks for diagnosing colon and lung cancer histopathological images](https://arxiv.org/pdf/2009.03878). The paper reports a different accuracy for lung and for colon cancer; since this model predicts both, the higher of the two is used as the target: **97.8987 %**.

### Architecture (`My_CNN`)

A convolutional network that classifies RGB histopathology images, resized to 256 x 256, into the 5 LC25000 classes.

| Block | Layers | Output size |
|-------|--------|-------------|
| Input | RGB image | 256 x 256 |
| 1 | Conv 3 to 8, ReLU | 256 x 256 |
| 2 | Conv 8 to 16, ReLU, MaxPool 2x2 | 128 x 128 |
| 3 | Conv 16 to 32, ReLU, MaxPool 2x2 | 64 x 64 |
| 4 | Conv 32 to 64, ReLU, MaxPool 2x2 | 32 x 32 |
| Head | Flatten, Linear, ReLU, Dropout (optional), Linear | 5 classes |

All convolutions use a 3x3 kernel, stride 1 and padding 1.

**Design choices**

- The number of feature maps increases from one block to the next: the deeper the network, the more features it extracts. The image size decreases because max pooling keeps only the most prominent features.
- The first block has no max pooling, since it only extracts simple features and pooling would be too early.
- Stride 1 with padding 1 preserves the spatial size, and max pooling (2x2, stride 2) has no overlap.
- ReLU is used to introduce non-linearity.

### Training setup

- **Loss function:** CrossEntropyLoss
- **Optimizer:** Adam
- **Learning rate:** 1e-3
  
### Results and lessons learned

- **What broke:** the model overfitted without reaching the target accuracy.
- **What I did:** I added dropout to prevent overfitting and increase robustness. A side experiment showed that adding more convolutional layers (with a higher dropout rate to compensate for the larger number of parameters) did not improve accuracy.
- **What I learned:** dropout can significantly improve the model, raising train accuracy without overfitting and giving a good test accuracy.

---

## 3. Temperature Prediction (RNN)

A regression model that predicts the temperature of the next hour from the previous 50 hours of sequential data.

### Dataset

Hourly weather and environmental readings (temperature, humidity, pressure, soil moisture, wind and rainfall) collected by an IoT monitoring system over about 4.5 months in 2025. The data is cleaned, in chronological order and stored as a CSV file.

- **Source:** [Weather_Prediction on Kaggle](https://www.kaggle.com/datasets/sachioaji/weather-prediction) (by sachioaji)

### Architecture (`my_RNN`)

A simple many-to-one RNN for regression:

- `nn.RNN(input_size, hidden_size, num_layers, batch_first=True)`: a vanilla recurrent layer. Input shape is `(batch, seq_length, input_size)` and output shape is `(batch, seq_length, hidden_size)`.
- `nn.Linear(hidden_size, 1)`: maps the final hidden state to a single output value.

**Forward pass**

1. The input sequence goes through the RNN, giving `out` of shape `(batch, seq_length, hidden_size)`.
2. `out[:, -1, :]` keeps only the last time step, which summarizes the whole sequence.
3. The linear layer maps it to the predicted temperature.

### Training setup

- **Loss function:** Cnn.MSELoss
- **Optimizer:** Adam
- **Learning rate:** 1e-3

### Results and lessons learned

- **Result:** a Mean Absolute Error of about 3.94 %, a good result for predicting the next hour's temperature from the previous 50 hours.
- **What I learned:** when column values differ a lot in scale, normalization helps reduce the error.

---

## Getting Started

### Run on Google Colab 

1. Click the **Open in Colab** badge next to the project you want.
2. Enable a GPU: `Runtime > Change runtime type > Hardware accelerator > GPU`.

No API key is needed. Datasets are either downloaded inside the notebook or uploaded manually to Colab when the notebook says so.

### Run locally

```bash
git clone https://github.com/khaoula9794/DLPytorch.git
cd DLPytorch
pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter
jupyter notebook
```

## Requirements

- Python 3.9+
- PyTorch and torchvision
- NumPy, Pandas, Matplotlib, scikit-learn
- Jupyter Notebook (only for local use)

On Colab, all of these are preinstalled.

## Acknowledgements

Based on the online deep learning course by **Warsh Academy**.

## Author

**Your Name**: AI Engineering student at USTHB, Algiers, Algeria.
