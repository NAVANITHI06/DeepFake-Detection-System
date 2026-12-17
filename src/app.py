
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# Get the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Model location
MODEL_PATH = BASE_DIR / "models" / "deepfake_cnn.keras"

# Flask configuration
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates")
)

# Load trained CNN model
model = tf.keras.models.load_model(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    score = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            image = Image.open(file.stream).convert("RGB")
            image = image.resize((128, 128))

            image_array = np.array(image) / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            result = float(
                model.predict(image_array, verbose=0)[0][0]
            )

            if result >= 0.5:
                prediction = "REAL FACE"
                score = round(result * 100, 2)
            else:
                prediction = "FAKE FACE"
                score = round((1 - result) * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        score=score
    )

if __name__ == "__main__":
    app.run(debug=True)