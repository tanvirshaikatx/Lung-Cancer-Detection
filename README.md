# 🫁 Lung Cancer Detection

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![HuggingFace](https://img.shields.io/badge/🤗-Spaces-ffd21e)

An AI-powered web application for automated detection and classification of lung cancer from histopathological images using deep learning.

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


### 🟢 Non-Cancerous Types
- **Lung Benign Tissue** - Healthy lung tissue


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

## 🛠️ Technical Implementation

### Model Architecture
- **Base Model**: EfficientNetB0 (pre-trained on ImageNet)
- **Transfer Learning**: Fine-tuned on histopathological images
- **Custom Classifier**: Dense layers on top of base model
- **Input Size**: 224×224×3 RGB images
- **Output**: 5-class softmax classifier

### Workflow
1. **Data Preprocessing**: Image resizing, normalization using EfficientNet preprocessing
2. **Transfer Learning**: Leveraged pre-trained EfficientNetB0 weights
3. **Fine-tuning**: Added custom dense layers for specific classification task
4. **Web Interface**: Built with Gradio for easy image upload and prediction
5. **Deployment**: Hosted on Hugging Face Spaces for public access

## 🏗️ Model Architecture Details

```python
Input (224×224×3)
    ↓
EfficientNetB0 Base (Pre-trained on ImageNet)
    ↓
GlobalAveragePooling2D
    ↓
Dense(512, activation='relu') + BatchNormalization + Dropout(0.5)
    ↓
Dense(256, activation='relu') + Dropout(0.3)
    ↓
Dense(5, activation='softmax')  # 5-class output

📈 Performance Metrics
Note: Performance may vary based on model training

Accuracy: ~95% (on test dataset)

Precision: ~94%

Recall: ~93%

Inference Time: < 2 seconds per image

⚠️ Medical Disclaimer
IMPORTANT: This is a research and educational tool

🚫 NOT for clinical diagnosis
🚫 NOT a substitute for medical professionals
🚫 NOT FDA approved

Always consult qualified healthcare professionals, pathologists, and oncologists for medical diagnosis and treatment decisions.

🤝 Contributing
We welcome contributions! Please feel free to:

🐛 Report bugs and issues

💡 Suggest new features

🔧 Submit pull requests

📚 Improve documentation

Contribution Steps
Fork the repository

Create feature branch (git checkout -b feature/improvement)

Commit changes (git commit -m 'Add some improvement')

Push to branch (git push origin feature/improvement)

Open a Pull Request

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments
Dataset: LC25000 Lung and Colon Cancer Dataset by Andrew Mosca

Frameworks: TensorFlow, Keras, Gradio

Deployment: Hugging Face Spaces

Inspiration: Medical AI research community

📞 Contact & Support
Developer: Tanvir Shaikat

GitHub: tanvirshaikatx

Hugging Face: tanvirshaikatx

Live Demo: Hugging Face Space

🌟 Star History
If you find this project useful, please consider giving it a star ⭐ on GitHub!
