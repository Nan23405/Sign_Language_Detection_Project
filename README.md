# 🤟 Sign Language Detection using Deep Learning

## 📌 Problem Statement

This project aims to recognize American Sign Language (ASL) alphabets using Deep Learning. The application allows users to upload an image or use a webcam for real-time sign prediction. The system was developed as part of a Data Science Internship project.

---

## 🚀 Features

- Predicts ASL alphabets (A–Z)
- Image Upload using Gradio GUI
- Real-time Webcam Prediction using OpenCV
- Confidence Score Display
- Time-based access restriction (6 PM – 10 PM)
- Deep Learning model based on MobileNetV2

---

## 📂 Dataset

The model was trained on a custom ASL alphabet dataset containing images organized into 26 classes (A–Z). Each class contains multiple hand sign images used for training and validation.

Dataset Structure:

```
Sign_detection_dataset/
└── dataset/
    ├── A-samples/
    ├── B-samples/
    ├── ...
    └── Z-samples/
```

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2 (Transfer Learning)
- OpenCV
- Gradio
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

---

## 🧠 Methodology

1. Collected and organized the ASL alphabet dataset.
2. Performed image preprocessing and normalization.
3. Applied data augmentation for better generalization.
4. Trained a baseline CNN model.
5. Improved performance using MobileNetV2 transfer learning.
6. Evaluated the model using accuracy, loss curves, confusion matrix, and classification report.
7. Saved the trained model.
8. Developed a Gradio GUI for image upload.
9. Built a real-time webcam application using OpenCV.

---

## 📊 Results

- Successfully classified 26 ASL alphabet classes.
- Achieved high validation accuracy using MobileNetV2.
- Generated:
  - Accuracy & Loss Curves
  - Confusion Matrix
  - Classification Report

- GUI
![alt text](image-1.png)



---

## 📁 Project Structure

```
Sign_Detection_Project/
│
├── Detect_SignLang.ipynb
├── app.py
├── webcam.py
├── README.md
├── requirements.txt
│
├── models/
│   └── sign_language_model.keras
│
└── Sign_detection_dataset/
```

---

## ▶️ How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Gradio Application

```bash
python app.py
```

### Run Webcam Detection

```bash
python webcam.py
```

---

## ⚠️ Time Restriction

The application is configured to run only between **6 PM and 10 PM** as specified in the internship requirements.

---

## 🚀 Future Improvements

- Integrate MediaPipe for accurate hand detection.
- Recognize complete words and sentences instead of individual letters.
- Deploy the application on cloud platforms.
- Improve robustness under varying lighting conditions.

---

## 👩‍💻 Author

**Nancy Singh**

B.Tech in Computer Science and Engineering (AI & ML)

VIT Bhopal University