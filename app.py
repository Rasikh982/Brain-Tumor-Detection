
from flask import Flask, jsonify, request
from flask_cors import CORS
from tensorflow.keras.models import load_model
from pathlib import Path
from PIL import Image
import numpy as np
import io

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "brain_tumor_model.keras"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

print("Loading Brain Tumor model...")
model = load_model(str(MODEL_PATH))
print("Model loaded successfully!")

@app.route("/")
def home():
    return jsonify({
        "message": "Brain Tumor AI Backend is running!"
    })

@app.route("/health")
def health():
    return jsonify({
        "status": "success",
        "model_loaded": True,
        "input_shape": str(model.input_shape),
        "output_shape": str(model.output_shape)
    })

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Image file is required"}), 400

    file = request.files["file"]

    if not file.filename:
        return jsonify({"error": "Please select an image"}), 400

    try:
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.asarray(image, dtype=np.uint8)
        image_array = image_array.astype(np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        index = int(np.argmax(predictions))

        return jsonify({
            "status": "success",
            "predicted_class": CLASSES[index],
            "confidence": round(float(predictions[index]) * 100, 2),
            "message": "Educational model prediction only. Not a medical diagnosis."
        })

    except Exception:
        return jsonify({
            "error": "Unable to process this image. Please upload a valid image."
        }), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
