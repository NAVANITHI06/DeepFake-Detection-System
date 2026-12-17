
import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "deepfake_cnn.keras"
TEST_DIR = BASE_DIR / "dataset" / "test"

# Check whether trained model exists
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Complete model training first."
    )

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load test images
test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(128, 128),
    batch_size=32,
    label_mode="binary",
    shuffle=False
)

print("\nClass names:", test_data.class_names)

# Evaluate model
test_loss, test_accuracy = model.evaluate(test_data)

print("\n========== MODEL PERFORMANCE ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Generate predictions
predictions = model.predict(test_data)
predicted_labels = (predictions.flatten() >= 0.5).astype(int)

# Get actual labels
actual_labels = np.concatenate([
    labels.numpy().flatten()
    for images, labels in test_data
]).astype(int)

# Display confusion matrix
print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(actual_labels, predicted_labels))

# Display classification report
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    actual_labels,
    predicted_labels,
    labels=[0, 1],
    target_names=["Fake", "Real"],
    zero_division=0
))
