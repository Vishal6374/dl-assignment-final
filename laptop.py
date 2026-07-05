import os
import time
import cv2
import numpy as np
from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model

app = Flask(__name__)

# 1. Configuration & Model Loading
MODEL_PATH = 'plant_disease_model.h5'
IMG_SIZE = 128  # Update this value if your model expects 256x256, 128x128, etc.
CONFIDENCE_THRESHOLD = 60.0  # Below this, flag prediction as "uncertain"

# Define your model's exact target class names in index order
CLASS_LABELS = [
    "Pepper__bell__Bacterial_spot",
    "Pepper__bell__healthy",
    "Potato__Early_blight",
    "Potato__healthy",
    "Potato__Late_blight",
    "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Bacterial_spot",
    "Tomato__Early_blight",
    "Tomato__healthy",
    "Tomato__Late_blight",
    "Tomato__Leaf_Mold",
    "Tomato__Septoria_leaf_spot",
    "Tomato__Spider_mites_Two_spotted_spider_mite"
]

if os.path.exists(MODEL_PATH):
    print("--> Loading plant disease classification model...")
    model = load_model(MODEL_PATH)
    print("--> Model loaded successfully.")
else:
    raise FileNotFoundError(f"Could not find {MODEL_PATH} in the current running directory.")

# 2. Shared state for the /result endpoint
latest_result = {
    "disease": "Waiting...",
    "confidence": None,
    "is_healthy": None,
    "uncertain": None,
    "timestamp": None
}


def format_label(label):
    """Turn raw class label into a readable display name."""
    return label.replace("___", " - ").replace("__", " - ").replace("_", " ").strip()


def build_prediction_payload(predictions):
    """Given a model output row, build the full result dict (top-1 + top-3)."""
    probs = predictions[0]
    best_idx = int(np.argmax(probs))
    confidence = float(probs[best_idx] * 100)
    raw_label = CLASS_LABELS[best_idx]

    # Top-3 predictions for extra context
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [
        {
            "label": CLASS_LABELS[i],
            "display_name": format_label(CLASS_LABELS[i]),
            "confidence": round(float(probs[i] * 100), 2)
        }
        for i in top3_idx
    ]

    payload = {
        "disease": raw_label,
        "display_name": format_label(raw_label),
        "confidence": round(confidence, 2),
        "is_healthy": "healthy" in raw_label.lower(),
        "uncertain": confidence < CONFIDENCE_THRESHOLD,
        "top3": top3,
        "timestamp": time.time()
    }
    return payload


# 3. Prediction Pipeline API Endpoint
@app.route('/predict', methods=['POST'])
def predict():
    global latest_result
    try:
        if not request.data:
            return jsonify({"error": "No image data received"}), 400

        # Get raw binary image data sent from the ESP32-CAM over the network
        file_bytes = np.frombuffer(request.data, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"error": "Invalid image data"}), 400

        cv2.imwrite("latest.jpg", img)

        # Pre-process the image frame to match model input parameters
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_normalized = img_resized / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)

        # Execute Neural Network inference
        predictions = model.predict(img_batch, verbose=0)
        payload = build_prediction_payload(predictions)

        latest_result = payload

        tag = "UNCERTAIN " if payload["uncertain"] else ""
        print(f"[INFERENCE] {tag}{payload['display_name']} ({payload['confidence']:.1f}%)")

        return jsonify(payload), 200

    except Exception as e:
        print(f"[ERROR] Inference loop failed: {str(e)}")
        return jsonify({"error": "Processing error", "details": str(e)}), 500


@app.route('/result')
def result():
    return jsonify(latest_result)


@app.route('/health')
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


if __name__ == '__main__':
    # Start the local server on Port 5000 accessible across your home network
    app.run(host='0.0.0.0', port=5000, debug=False)