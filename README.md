# 🔐 Multi-Modal Biometric Recognition System (Face & Voice)

A comprehensive Python-based security and authentication application that integrates **Facial Recognition** and **Voice Recognition** to accurately identify and verify users using machine learning models.

---

## 🚀 Features
- **Facial Recognition:** Detects and identifies users using trained face data and `.pkl` models.
- **Voice Authentication:** Analyzes audio samples (`.wav`) and extracts vocal features for speaker identification.
- **Multi-Modal Integration:** Designed to handle multiple types of biometric data (Face, Voice, and Fingerprints) for enhanced system accuracy.
- **Interactive Application:** A main script (`app.py`) that brings the models together for seamless testing and verification.

## 🛠️ Tech Stack
![Python](https://img.shields.io/badge/-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/-OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/-Scikit--Learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Audio Processing](https://img.shields.io/badge/-Audio%20Processing-000000?style=flat-square&logo=python&logoColor=white)

---

## 📂 Project Structure
```text
├── faces_data/                  # Raw and processed facial images
├── voice_samples/               # Audio recordings for voice recognition
├── fingurpribt_data/            # Fingerprint data samples
├── Notebooks/                   # Jupyter notebooks for data exploration and model training
├── training_data/               # Datasets used for model training
├── model.pkl / voice_model.pkl  # Trained Machine Learning models
├── app.py                       # Main application script
├── requirments.txt              # Python dependencies
└── README.md                    # Project documentation