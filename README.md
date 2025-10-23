# 🫁 Lung & Colon Cancer Detection

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![HuggingFace](https://img.shields.io/badge/🤗-Spaces-ffd21e)

An AI-powered web application for automated detection and classification of lung and colon cancer from histopathological images using deep learning.

## 🚀 Live Demo

**Try the live application here:**  
👉 [https://huggingface.co/spaces/tanvirshaikatx/lung-cancer-detection](https://huggingface.co/spaces/tanvirshaikatx/lung-cancer-detection)

## 📖 Overview

This project implements a deep learning solution for automated classification of histopathological images into five distinct categories, enabling early detection of cancerous tissues with AI assistance.

![Demo](https://img.shields.io/badge/Demo-Available-success)

## 🎯 Classification Categories

### 🔴 Cancerous Types
- **Lung Adenocarcinoma** - Malignant lung cancer
- **Lung Squamous Cell Carcinoma** - Another type of lung cancer  
- **Colon Adenocarcinoma** - Malignant colon cancer

### 🟢 Non-Cancerous Types
- **Lung Benign Tissue** - Healthy lung tissue
- **Colon Benign Tissue** - Healthy colon tissue

## 📊 Dataset

This project uses the **LC25000 Lung and Colon Histopathological Image Dataset** from Kaggle:

🔗 **Dataset Link**: [https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images?resource=download-directory)

### Dataset Statistics
- **Total Images**: 25,000
- **Classes**: 5
- **Image Size**: 768×768 pixels
- **Balance**: 5,000 images per class
- **Format**: JPEG

## 🛠️ Technical Stack

- **Framework**: TensorFlow & Keras
- **Frontend**: Gradio
- **Computer Vision**: OpenCV
- **Deployment**: Hugging Face Spaces
- **Model**: Custom CNN Architecture

## 🏗️ Model Architecture

```python
Input (224×224×3)
    ↓
Conv2D (32 filters) + BatchNorm + ReLU + MaxPooling
    ↓
Conv2D (64 filters) + BatchNorm + ReLU + MaxPooling  
    ↓
Conv2D (128 filters) + BatchNorm + ReLU + MaxPooling
    ↓
GlobalAveragePooling2D
    ↓
Dense (256) + Dropout (0.5)
    ↓
Dense (128) + Dropout (0.3)
    ↓
Output (5 classes) + Softmax