# 🧠 Brain Tumor Detection AI

An end-to-end **Brain MRI Classification** web application powered by deep learning (EfficientNetB0 / TensorFlow / Keras) that classifies brain MRI scans into four categories for educational purposes.

> **⚠️ Medical Disclaimer:** This project is strictly an **educational machine-learning demonstration**. It is **not** clinically validated and must **not** be used for medical diagnosis, screening, or treatment decisions.

---

## 🌐 Live Links

| Component | Platform | URL |
| :--- | :--- | :--- |
| **Web App (Frontend)** | Vercel | https://brain-tumor-detection-kappa-jet.vercel.app/ |
| **REST API (Backend)** | Railway | https://brain-tumor-detection-production-6a0094a1.up.railway.app |
| **Health Check** | Railway | https://brain-tumor-detection-production-6a0094a1.up.railway.app/health |
| **Model Weights (`v1.0`)** | GitHub Releases | https://github.com/Rasikh982/Brain-Tumor-Detection/releases/tag/v1.0 |
| **Source Code** | GitHub | https://github.com/Rasikh982/Brain-Tumor-Detection |

---

## 📌 Project Overview

This project walks through the complete lifecycle of an applied AI/ML product — from **SQL-based data exploration** and **Jupyter Notebook model training**, to an interactive **Streamlit prototype**, and finally a decoupled **full-stack production deployment** with a static frontend on **Vercel** and a live inference API on **Railway**.

### Classification Categories (4 Classes)
- **Glioma** (`glioma`)
- **Meningioma** (`meningioma`)
- **No Tumor** (`notumor`)
- **Pituitary** (`pituitary`)

---

## 🔄 End-to-End Development Journey

```text
1. SQL Queries & Data Exploration
        │
        ▼
2. Jupyter Notebook (.ipynb) — Preprocessing, Training & Model Export
        │
        ▼
3. Model Hosting — GitHub Releases (v1.0 / brain_tumor_model.keras)
        │
        ▼
4. Prototype App — Streamlit (streamlit_app.py)
        │
        ▼
5. Production Full-Stack Deployment
   ├── Backend API  → Flask + Gunicorn + TensorFlow CPU on Railway
   └── Frontend UI  → HTML / CSS / JS on Vercel
```

### 1. SQL Queries & Data Analysis
The project began with structured **SQL queries** to explore, organize, filter, and summarize dataset records before moving into the modeling phase. *(Add your `.sql` scripts or database summary table here if you upload them to the repository.)*

### 2. Model Development (Jupyter Notebook `.ipynb`)
An **EfficientNetB0-based** deep learning classifier was built, trained, and exported in a Jupyter Notebook:
- Input image resizing to `224 × 224` RGB
- Transfer learning backbone with built-in preprocessing layers (`Rescaling` / `Normalization`)
- `GlobalAveragePooling2D` → `Dropout` → `Dense(4, softmax)` classification head
- Saved as a native Keras 3 artifact: `brain_tumor_model.keras` (~27.6 MB)

### 3. Model Hosting via GitHub Releases
Because the trained `.keras` file (~27.6 MB / 28,983,972 bytes) exceeds standard browser upload limits on GitHub, the weights are versioned and hosted via **GitHub Releases**:
```text
https://github.com/Rasikh982/Brain-Tumor-Detection/releases/download/v1.0/brain_tumor_model.keras
```

### 4. Streamlit Prototype (`streamlit_app.py`)
To quickly validate inference and user interaction, an initial web interface was built and deployed with **Streamlit**:
- Downloads and caches the model with `@st.cache_resource`
- Supports `.jpg`, `.jpeg`, and `.png` MRI uploads
- Displays the uploaded scan, predicted class, confidence percentage, and educational disclaimer

### 5. Production Deployment (Vercel + Railway)
To move beyond a prototype into a scalable client-server architecture:
- **Backend (Railway):** Containerized Flask + Gunicorn REST API running on Python `3.12` with `tensorflow-cpu`, downloading the release model during build and loading it safely in a background thread.
- **Frontend (Vercel):** Lightweight, fast static web UI (`index.html`, `style.css`, `script.js`) communicating with the Railway API via `fetch()` with CORS enabled.

---

## 🧠 Model Specifications

| Property | Value |
| :--- | :--- |
| **Model File** | `brain_tumor_model.keras` |
| **File Size** | ~27.6 MB (28,983,972 bytes) |
| **Architecture** | EfficientNetB0-based Functional Model (241 layers) |
| **Input Shape** | `(None, 224, 224, 3)` |
| **Output Shape** | `(None, 4)` (`softmax`) |
| **Saved With** | Keras `3.15.1` |
| **Class Order** | `["glioma", "meningioma", "notumor", "pituitary"]` |

---

## 🏗️ System Architecture

```text
User Browser (Vercel)
  │  HTML / CSS / JS (index.html, style.css, script.js)
  │  POST /predict (multipart/form-data, field: "file")
  ▼
Railway Cloud Backend (Gunicorn, Port 8080)
  │  Flask + Flask-CORS (app.py)
  │  Pillow (RGB + 224×224 resize) → NumPy float32 tensor
  ▼
TensorFlow CPU 2.22.1 + Keras 3.15.1
  │  /app/model/brain_tumor_model.keras
  ▼
JSON Prediction Response (class, confidence %, disclaimer)
```

---

## 📡 API Reference

### `GET /`
Check if the backend service is running.

**Response (`200 OK`):**
```json
{
  "message": "Brain Tumor AI Backend is running!"
}
```

### `GET /health`
Check model loading status and input/output shapes.

**Response (`200 OK`):**
```json
{
  "input_shape": "(None, 224, 224, 3)",
  "model_loaded": true,
  "output_shape": "(None, 4)",
  "status": "success"
}
```

### `POST /predict`
Upload an MRI image (`JPG`, `JPEG`, or `PNG`) using multipart form-data with the field name **`file`**. Maximum upload size: **10 MB**.

**Example `curl` request:**
```bash
curl -X POST https://brain-tumor-detection-production-6a0094a1.up.railway.app/predict \
  -F "file=@path/to/mri_image.jpg"
```

**Example Response (`200 OK`):**
```json
{
  "confidence": 89.51,
  "message": "Educational model prediction only. Not a medical diagnosis.",
  "predicted_class": "glioma",
  "status": "success"
}
```

**Error Responses:**
- `400 Bad Request` — Missing image file, empty filename, or unreadable image
- `503 Service Unavailable` — Model is still loading in the background

---

## 📂 Repository Structure

```text
Brain-Tumor-Detection/
├── app.py              # Flask REST API backend (Railway)
├── requirements.txt    # Pinned production Python dependencies
├── index.html          # Frontend markup (Vercel)
├── style.css           # Frontend styling (Vercel)
├── script.js           # Upload preview & API fetch logic (Vercel)
└── streamlit_app.py    # Earlier Streamlit prototype app
```

> **Note:** The trained model (`brain_tumor_model.keras`) is fetched automatically from GitHub Releases rather than committed directly to the repository.

---

## 🛠️ Tech Stack & Pinned Dependencies

- **Data & Training:** SQL, Jupyter Notebook (`.ipynb`), TensorFlow / Keras, NumPy
- **Prototype UI:** Streamlit
- **Backend API:** Python `3.12`, Flask, Flask-CORS, Gunicorn, Pillow
- **Inference Runtime (Pinned for Compatibility):**
  - `tensorflow-cpu==2.22.1`
  - `keras==3.15.1`
  - `numpy==2.5.5`
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Hosting & CI/CD:** GitHub, GitHub Releases, Railway (Backend), Vercel (Frontend)

---

## 💻 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/Rasikh982/Brain-Tumor-Detection.git
cd Brain-Tumor-Detection
```

### 2. Install dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Flask Backend
The backend automatically downloads `brain_tumor_model.keras` from GitHub Releases into `model/` if it is not already present locally.
```bash
python app.py
```
Backend runs at `http://127.0.0.1:5000`.

### 4. Run the Frontend Locally
For local testing, temporarily point the `fetch(...)` URL in `script.js` to `http://127.0.0.1:5000/predict`, then open `index.html` in your browser (or serve it with a local static server).

### 5. Run the Streamlit Prototype (Optional)
```bash
pip install streamlit
streamlit run streamlit_app.py
```

---

## 🐞 Real-World Deployment Challenges Solved

During production deployment on Railway and Vercel, several real engineering issues were diagnosed and resolved:

1. **NumPy `2.6.0` + TensorFlow `2.22.1` Import Crash (`_tf_api_names`):**
   Pinned `numpy==2.5.5` to avoid the known upstream incompatibility (`tensorflow#131900`).
2. **NumPy C-API Mismatch (`0x12` vs `0x11`) & Worker `SIGSEGV`:**
   Resolved segmentation faults during Keras `Normalization` layer deserialization by replacing `numpy==1.26.4` with NumPy 2.x (`numpy==2.5.5`) and matching the exact Keras version used to save the model (`keras==3.15.1`).
3. **Slimmer CPU-Only Production Image:**
   Switched from GPU `tensorflow` (~606 MB wheel) to `tensorflow-cpu==2.22.1` (~280 MB wheel) to reduce build time, memory footprint, and CUDA initialization warnings on CPU-only Railway containers.
4. **Railway Build Cache & Target Port Alignment:**
   Rebuilt cleanly without stale cached layers and aligned Railway's Public Networking target port to `8080` to match Gunicorn (`0.0.0.0:$PORT`).
5. **Vercel Static Preset Configuration:**
   Selected the **`Other`** application preset on Vercel (instead of auto-detected `Python`) so the frontend deploys purely as a static site while inference runs on Railway.

---

## 🔮 Future Improvements

- Display probability bars for all 4 classes instead of only the top prediction
- Add drag-and-drop image upload with richer loading states
- Add Grad-CAM heatmap visualization for explainability
- Commit the SQL scripts and `.ipynb` training notebook with evaluation metrics (confusion matrix, precision, recall, F1-score)

---

## 👤 Author

**Rasikh**
- GitHub: [@Rasikh982](https://github.com/Rasikh982)

---

## ⚠️ Disclaimer

This application is created strictly for **educational and learning purposes**. It is not intended for clinical use and does not provide medical advice or diagnosis. Always consult a qualified healthcare professional for medical evaluation.
