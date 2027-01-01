from flask import Flask, jsonify, request
from flask_cors import CORS
from pathlib import Path
from PIL import Image
import numpy as np
import io
import threading
import traceback
import urllib.request

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MODEL_URL = (
    "https://github.com/Rasikh982/Brain-Tumor-Detection/"
    "releases/download/v1.0/brain_tumor_model.keras"
)
MIN_MODEL_BYTES = 20_000_000

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

model = None
startup_error = None


def model_path():
    here = Path(__file__).resolve().parent
    candidates = [
        here / "model" / "brain_tumor_model.keras",
        here.parent / "model" / "brain_tumor_model.keras",
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size >= MIN_MODEL_BYTES:
            return path

    target = candidates[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model to {target}", flush=True)
    urllib.request.urlretrieve(MODEL_URL, target)
    print(f"Downloaded {target.stat().st_size} bytes", flush=True)
    return target


def load_brain_model():
    global model, startup_error
    try:
        try:
            from tensorflow.keras.models import load_model
        except Exception:
            import keras
            load_model = keras.models.load_model

        path = model_path()
        print(f"Loading model from {path}", flush=True)
        model = load_model(str(path), compile=False)
        print("Model loaded successfully!", flush=True)
    except Exception:
        startup_error = traceback.format_exc()
        print(startup_error, flush=True)


threading.Thread(target=load_brain_model, daemon=True).start()


@app.route("/")
def home():
    return jsonify({
        "message": "Brain Tumor AI Backend is running!"
    })


@app.route("/health")
def health():
    if startup_error:
        return jsonify({
            "status": "error",
            "detail": startup_error
        }), 500

    if model is None:
        return jsonify({
            "status": "loading"
        }), 503

    return jsonify({
        "status": "success",
        "model_loaded": True,
        "input_shape": str(model.input_shape),
        "output_shape": str(model.output_shape)
    })


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": "Model is still loading. Try again in a minute."
        }), 503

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
