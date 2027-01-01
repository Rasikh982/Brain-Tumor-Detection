
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
import urllib.request

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Brain Tumor Detection")
st.write("Upload an MRI image for an educational AI prediction.")

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

MODEL_URL = (
    "https://github.com/Rasikh982/Brain-Tumor-Detection/"
    "releases/download/v1.0/brain_tumor_model.keras"
)

MODEL_PATH = Path(__file__).parent / "model" / "brain_tumor_model.keras"


@st.cache_resource
def load_brain_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    return tf.keras.models.load_model(str(MODEL_PATH))


uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded MRI Image", width="stretch")

    if st.button("Predict", type="primary"):
        try:
            with st.spinner("Loading model and predicting..."):
                model = load_brain_model()

                processed = image.resize((224, 224))
                image_array = np.asarray(
                    processed, dtype=np.float32
                )
                image_array = np.expand_dims(image_array, axis=0)

                predictions = model.predict(
                    image_array, verbose=0
                )[0]

                index = int(np.argmax(predictions))

            st.success(f"Prediction: {CLASSES[index]}")
            st.write(
                f"Confidence: {predictions[index] * 100:.2f}%"
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.warning(
    "Educational AI prediction only. "
    "This application is not a medical diagnosis."
)
