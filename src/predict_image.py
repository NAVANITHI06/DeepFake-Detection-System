
import tensorflow as tf
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "deepfake_cnn.keras"

# Check model availability
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

# Load trained CNN model
model = tf.keras.models.load_model(MODEL_PATH)

print("DeepFake Detection System")
print("-------------------------")

# Get image path from user
image_path = input("Enter the full path of the face image: ").strip().strip('"')

image_file = Path(image_path)

if not image_file.is_file():
    raise FileNotFoundError("Image file not found. Check the path.")

# Load and preprocess image
image = tf.keras.utils.load_img(
    image_file,
    target_size=(128, 128)
)

image_array = tf.keras.utils.img_to_array(image)
image_array = image_array / 255.0
image_array = np.expand_dims(image_array, axis=0)

# Predict
prediction = float(model.predict(image_array, verbose=0)[0][0])

print("\n========== PREDICTION RESULT ==========")

# Class mapping: Fake = 0, Real = 1
if prediction >= 0.5:
    print("Prediction: REAL FACE")
    print(f"Model score: {prediction * 100:.2f}%")
else:
    print("Prediction: FAKE FACE")
    print(f"Model score: {(1 - prediction) * 100:.2f}%")

print("\nAnalysis completed!")
print("Note: This is an experimental model prediction,")
print("not proof that an image is authentic or manipulated.")
