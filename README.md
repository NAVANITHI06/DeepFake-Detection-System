
# DeepFake Detection System

## 1. Project Overview

The DeepFake Detection System is an AI-based image classification application that identifies whether an uploaded face image is classified as REAL or FAKE.

It uses a Convolutional Neural Network (CNN) built with TensorFlow and provides a web interface using Flask.

## 2. Objectives

- Detect AI-generated or manipulated face images.
- Apply deep learning for image classification.
- Provide an easy-to-use image upload interface.
- Display prediction results and model scores.

## 3. Technologies Used

- Python
- TensorFlow and Keras
- Convolutional Neural Network (CNN)
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Flask
- HTML and CSS

## 4. Project Structure

## 4. Project Structure

```text
DeepFake-Detection-System/
│
├── models/
│   └── deepfake_cnn.keras
│
├── src/
│   ├── app.py
│   ├── prepare_dataset.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict_image.py
│
├── templates/
│   └── index.html
│
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

**Note:** The dataset and Python virtual environment are maintained locally and are not uploaded to this repository.

## 5. Working Process

1. Dataset collection
2. Image preprocessing and resizing
3. Dataset splitting into training, validation and testing
4. CNN model development
5. Model training
6. Model evaluation
7. Image upload through Flask
8. Real/Fake prediction display

## 6. Model Architecture

The CNN model consists of:

- Input image layer (128 × 128)
- Image normalization
- Convolutional layers
- ReLU activation
- Max pooling layers
- Flatten layer
- Dense layer
- Dropout layer
- Sigmoid output layer

## 7. Application Features

- Image upload
- Image preview
- CNN-based prediction
- Real or Fake classification
- Model score display
- Web-based interface

## 8. How to Run

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start the Flask application:

```powershell
python src/app.py
```

Open in browser:

http://127.0.0.1:5000/

## 9. Limitations

- Currently supports face image classification, not video analysis.
- Performance depends on the quality and diversity of training data.
- Model scores are not calibrated probabilities.
- Predictions are experimental and should not be treated as proof of authenticity.

## 10. Future Enhancements

- Video-based deepfake detection
- Transfer learning using pretrained CNN architectures
- Larger and more diverse datasets
- Improved model accuracy and robustness
- Explainable AI visualizations
- Model deployment using cloud services

## 11. Disclaimer

This project is developed for educational and experimental purposes.
It should not be used as the sole basis for determining whether an image is authentic.
