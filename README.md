# Human Face Emotion Detection Using Deep Learning

## Project Overview

Human Face Emotion Detection is a Deep Learning project that automatically identifies human emotions from facial images. The system is trained on the FER-2013 dataset and classifies facial expressions into seven different emotion categories.

The project explores multiple Deep Learning approaches, starting from a custom Convolutional Neural Network (CNN) built from scratch and progressing to advanced Transfer Learning using ResNet50V2. Various regularization techniques and class balancing methods are applied to improve model generalization and performance.

---

## Problem Statement

Facial expressions are one of the most important forms of non-verbal communication. Automatically recognizing emotions from facial images can be useful in applications such as:

* Human-Computer Interaction
* Mental Health Monitoring
* Smart Surveillance Systems
* Customer Sentiment Analysis
* Virtual Assistants
* Educational Technologies

The objective of this project is to develop a robust emotion recognition model capable of accurately classifying facial expressions into predefined emotion categories.

---

## Dataset

### FER-2013 Dataset

The project uses the FER-2013 (Facial Expression Recognition 2013) dataset.

### Emotion Classes

| Class | Emotion  |
| ----- | -------- |
| 0     | Angry    |
| 1     | Disgust  |
| 2     | Fear     |
| 3     | Happy    |
| 4     | Neutral  |
| 5     | Sad      |
| 6     | Surprise |

### Dataset Characteristics

* Grayscale facial images
* Image Size: 48 × 48 pixels
* Seven emotion categories
* Real-world facial expressions
* Class imbalance present in some categories

---

## Project Workflow

### 1. Data Collection

* Download FER-2013 dataset
* Extract dataset structure
* Organize train and test directories

### 2. Exploratory Data Analysis (EDA)

Performed detailed dataset analysis including:

* Class distribution analysis
* Total image count visualization
* Sample image visualization
* Image dimension verification
* Grayscale image validation
* Corrupted image detection

### 3. Data Preprocessing

Image preprocessing pipeline:

* Image normalization (1/255 scaling)
* Training-validation split
* Batch generation using ImageDataGenerator
* Data loading and preparation

Configuration:

```python
Image Size : 48 x 48
Color Mode : Grayscale
Batch Size : 64
Validation Split : 20%
```

---

## Model Architectures

### Model 1: Custom CNN From Scratch

Architecture:

* Conv2D (32 Filters)

* Conv2D (64 Filters)

* Batch Normalization

* Max Pooling

* Dropout

* Conv2D (128 Filters)

* Conv2D (256 Filters)

* Batch Normalization

* Max Pooling

* Dropout

* Flatten Layer

* Dense (512)

* Dropout

* Output Layer (Softmax)

Purpose:

* Learn facial features directly from data
* Establish baseline performance

---

### Model 2: Regularized CNN

Enhanced version of the custom CNN using:

#### Regularization Techniques

* Batch Normalization
* Dropout Layers
* Early Stopping
* Reduce Learning Rate on Plateau
* Model Checkpointing
* CSV Logging

Benefits:

* Reduced overfitting
* Improved generalization
* Stable training process

---

### Model 3: ResNet50V2 Transfer Learning

Transfer Learning approach using a pretrained ResNet50V2 model.

Features:

* Pretrained ImageNet weights
* Fine-tuning of deeper layers
* Global Average Pooling
* Dense Classification Head
* Softmax Output Layer

Advantages:

* Faster convergence
* Better feature extraction
* Higher generalization capability

---

## Handling Class Imbalance

The dataset contains unequal class distributions.

To address this issue:

```python
compute_class_weight()
```

Class weights were calculated and applied during model training to improve learning for minority classes.

---

## Training Configuration

### Optimizer

```python
Adam
Learning Rate = 0.0001
```

### Callbacks

* EarlyStopping
* ReduceLROnPlateau
* ModelCheckpoint
* CSVLogger

These callbacks help prevent overfitting and save the best-performing model.

---

## Model Evaluation

The models were evaluated using:

### Classification Metrics

* Accuracy
* Precision
* Recall
* F1-Score

### Visualization Techniques

* Training Accuracy Curves
* Validation Accuracy Curves
* Loss Curves
* Confusion Matrix
* Random Prediction Visualization

---

## Technologies Used

### Programming Language

* Python

### Deep Learning Frameworks

* TensorFlow
* Keras

### Data Processing

* NumPy
* Pandas

### Visualization

* Matplotlib
* Seaborn

### Machine Learning Utilities

* Scikit-Learn

### Development Environment

* Google Colab

---

## Project Structure

```text
HumanFaceEmotionDetection/
│
├── dataset/
│
├── notebooks/
│   └── humanFaceEmotionDetection.ipynb
│
├── models/
│   ├── Custom_CNN_From_Scratch
│   ├── Custom_CNN_With_Regularization
│   └── ResNet50V2_Transfer_Learning
│
├── outputs/
│   ├── confusion_matrices
│   ├── training_logs
│   └── prediction_results
│
└── README.md
```

---

## Key Learnings

* Convolutional Neural Networks (CNNs)
* Transfer Learning
* ResNet50V2 Architecture
* Facial Emotion Recognition
* Data Preprocessing
* Batch Normalization
* Dropout Regularization
* Class Imbalance Handling
* Performance Evaluation Metrics
* Model Fine-Tuning

---

## Future Improvements

* Data Augmentation
* Vision Transformers (ViT)
* EfficientNet-Based Models
* Real-Time Webcam Emotion Detection
* Model Deployment using Streamlit
* Mobile Application Integration
* Hyperparameter Optimization

---

## Conclusion

This project demonstrates a complete Deep Learning pipeline for facial emotion recognition, covering data analysis, preprocessing, custom CNN development, regularization techniques, transfer learning, and comprehensive evaluation. The comparison of multiple architectures provides valuable insights into the effectiveness of modern Deep Learning approaches for emotion classification tasks.
