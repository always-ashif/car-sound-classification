# Motor Sound Classification Using CNN and Machine Learning

## Overview

This project focuses on classifying motor sounds into **Diesel** and **Petrol** using Audio Signal Processing, Librosa, Deep Learning, and Machine Learning algorithms.

Audio files are processed using Librosa to extract numerical audio features and generate Mel Spectrograms.

Two approaches are implemented:

1. **Deep Learning:** A Convolutional Neural Network (CNN) trained using Mel Spectrogram images.
2. **Machine Learning:** Three classification algorithms trained using extracted numerical audio features.

The objective is to compare different classification approaches for Petrol and Diesel motor sound recognition.

> **Note:** This project uses a relatively small dataset, so the model performance may not generalize well to larger and more diverse datasets.

## Dataset

The dataset was obtained from Kaggle.

**Kaggle Dataset:**  
[Motor Sound Detect Dataset](https://www.kaggle.com/datasets/alwaysashif/motor-sound-detect)

### Dataset Distribution

| Class | Samples |
|---|---:|
| Diesel Motor Sound | 183 |
| Petrol Motor Sound | 137 |
| **Total** | **320** |

## Audio Feature Extraction

Audio features were extracted using **Librosa**.

The extracted features include:

- Zero Crossing Rate (ZCR)
- RMS Energy
- MFCC (Mel-Frequency Cepstral Coefficients)
- Spectral Centroid
- Spectral Bandwidth
- Spectral Rolloff
- Chroma Features
- Mel Spectrogram

The numerical features were used for traditional Machine Learning algorithms, while Mel Spectrograms were converted into 2D images for CNN training.

## Project Workflow

```text
                 Audio Files
                      |
                      v
             Librosa Processing
                      |
                      v
              Audio Feature Extraction
                      |
            +---------+----------+
            |                    |
            v                    v
     Numerical Features    Mel Spectrogram
            |                    |
            v                    v
    Machine Learning       Image Processing
            |                    |
      +-----+------+             v
      |     |      |            CNN
      v     v      v             |
     RF    SVM   XGBoost         |
      |     |      |             |
      +-----+------+-------------+
                      |
                      v
              Classification
                      |
                 Diesel/Petrol
```

## 1. Machine Learning Approach

Three supervised Machine Learning algorithms were implemented using the extracted numerical audio features.

### Algorithms Used

**1. Random Forest Classifier**
- Ensemble learning algorithm based on multiple Decision Trees.
- Uses bootstrap sampling and feature randomness.
- Combines predictions through majority voting.

**2. Support Vector Machine (SVM)**
- Margin-based classification algorithm.
- Uses the RBF kernel to identify nonlinear decision boundaries.
- Feature scaling was performed using StandardScaler.

**3. XGBoost Classifier**
- Gradient boosting-based ensemble algorithm.
- Builds Decision Trees sequentially.
- Each new tree attempts to improve the previous ensemble's predictions.

### Data Preprocessing

- Input features: Extracted numerical audio features.
- Target variable: Diesel / Petrol.
- Train-Test Split: 80% Training and 20% Testing.
- SVM: StandardScaler for feature normalization.
- XGBoost: Label Encoding for target classes.

### Machine Learning Results

The following results were obtained using the same test dataset.

| Algorithm | Accuracy |
|---|---:|
| SVM | **87.50%** |
| XGBoost | **87.50%** |
| Random Forest | **85.94%** |

### Machine Learning Performance Comparison

SVM and XGBoost achieved the highest test accuracy of **87.50%**, while Random Forest achieved **85.94%**.

These results indicate that SVM and XGBoost performed slightly better than Random Forest on the current test split.

## 2. Deep Learning Approach — CNN

A Convolutional Neural Network (CNN) was implemented using Mel Spectrogram images.

### Data Preprocessing

Mel Spectrogram images were:

- Resized to **256 × 256**.
- Rescaled from **0–255 to 0–1**.
- Divided into:
  - 80% Training
  - 10% Validation
  - 10% Testing

### CNN Model Configuration

| Parameter | Configuration |
|---|---|
| Model | CNN |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Output Activation | Sigmoid |
| Evaluation Metric | Accuracy |

### CNN Results

| Dataset | Accuracy |
|---|---:|
| Training | **84.38%** |
| Validation | **78.12%** |
| Testing | **84.38%** |

The CNN model was evaluated using Accuracy, Classification Report, and Confusion Matrix.

## Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Kaggle

## Conclusion

This project explores both traditional Machine Learning and Deep Learning approaches for motor sound classification.

Three Machine Learning algorithms were evaluated using numerical audio features. SVM and XGBoost achieved the highest accuracy of **87.50%**, followed by Random Forest with **85.94%**.

The CNN model, trained using Mel Spectrogram images, achieved **84.38% testing accuracy**.

The results demonstrate how audio signal processing techniques can be combined with different Machine Learning and Deep Learning algorithms to classify Petrol and Diesel motor sounds.

Since the dataset contains only 320 samples, further evaluation using larger and more diverse audio datasets is required to assess generalization.

## Author

**Ashif Ali**

GitHub: [@always-ashif](https://github.com/always-ashif)
