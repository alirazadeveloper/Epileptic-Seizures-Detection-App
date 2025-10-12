import os
import uuid
import numpy as np

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

# Audio + model
from scipy.io import wavfile
from scipy.signal import resample
import tensorflow as tf
from tensorflow.keras.models import load_model

# ----------------------------
# Config
# ----------------------------
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "seizure_model.h5")
ALLOWED_EXTENSIONS = {"wav"}
DEFAULT_TARGET_SR = 256        # <- adjust to your training SR
DEFAULT_DURATION_SEC = 10.0    # <- adjust to your training window length
THRESHOLD = 0.5                # <- decision threshold (tune per validation)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100MB max

# ----------------------------
# Load model once at startup
# ----------------------------
try:
    # If your model uses custom layers, pass custom_objects={}
    model = load_model(MODEL_PATH, compile=False)
except Exception as e:
    model = None
    print(f"[ERROR] Failed to load model: {e}")

# ----------------------------
# Utilities
# ----------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def _force_mono(x: np.ndarray) -> np.ndarray:
    # (samples, channels) -> mono
    if x.ndim == 2:
        return np.mean(x, axis=1)
    return x

def _normalize_signal(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    if np.max(np.abs(x)) > 0:
        x = x / np.max(np.abs(x))
    return x

def _center_crop_or_pad(x: np.ndarray, target_len: int) -> np.ndarray:
    n = len(x)
    if n == target_len:
        return x
    if n > target_len:
        start = (n - target_len) // 2
        return x[start:start + target_len]
    # pad
    pad = target_len - n
    left = pad // 2
    right = pad - left
    return np.pad(x, (left, right), mode="constant")

def preprocess_wav_to_model_input(filepath: str, model_input_shape) -> np.ndarray:
    """Reads a .wav, resamples/normalizes to match a simple 1D CNN/RNN/MLP input.
    Because we don't know your exact training pipeline, this produces a reasonable
    default:
      - mono
      - resample to DEFAULT_TARGET_SR
      - center-crop/pad to DEFAULT_DURATION_SEC
      - normalize to [-1, 1]
      - shape to match common Keras inputs: (1, timesteps, 1) or (1, timesteps)
    Adjust as needed to match your training.
    """
    sr, data = wavfile.read(filepath)
    x = _force_mono(data)
    x = _normalize_signal(x)

    target_len = int(DEFAULT_TARGET_SR * DEFAULT_DURATION_SEC)

    # Resample
    if sr != DEFAULT_TARGET_SR:
        x = resample(x, int(len(x) * (DEFAULT_TARGET_SR / sr)))

    # Ensure fixed length
    x = _center_crop_or_pad(x, target_len)

    # Match model input shape
    # model_input_shape typically like: (None, T, C) or (None, T) or (None, T, 1)
    # We'll best-effort adapt:
    x = x.astype(np.float32)

    # If the model expects rank 3 (batch, timesteps, channels)
    if len(model_input_shape) == 3:
        # e.g., (None, T, 1)
        x = np.expand_dims(x, axis=-1)   # (T, 1)
        x = np.expand_dims(x, axis=0)    # (1, T, 1)
        return x

    # If the model expects rank 2 (batch, features)
    if len(model_input_shape) == 2:
        x = np.expand_dims(x, axis=0)    # (1, T)
        return x

    # Fallback: add dims to (1, T, 1)
    x = np.expand_dims(x, axis=(0, -1))
    return x

def postprocess_prediction(y_pred) -> float:
    """Return seizure probability as a float in [0, 1].
    If the model outputs logits or multi-class, adapt here.
    """
    y = np.array(y_pred)
    # Common cases:
    # 1) Binary sigmoid: shape (1,1)
    # 2) Binary sigmoid: shape (1,)
    # 3) Softmax 2-class: shape (1,2)
    if y.ndim == 2 and y.shape[-1] == 2:
        # assume softmax [non-seizure, seizure]
        prob = float(y[0, 1])
    else:
        prob = float(y.ravel()[0])
        # clip to [0,1] just in case
        prob = max(0.0, min(1.0, prob))
    return prob

# ----------------------------
# Routes
# ----------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", message=None, error=None, prob=None, is_seizure=None)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template(
            "index.html",
            message=None,
            error="Model failed to load. Check models/seizure_model.h5.",
            prob=None,
            is_seizure=None,
        )

    if "file" not in request.files:
        return render_template("index.html", error="No file part in request.", message=None, prob=None, is_seizure=None)

    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", error="No file selected.", message=None, prob=None, is_seizure=None)

    if not allowed_file(file.filename):
        return render_template("index.html", error="Only .wav files are supported.", message=None, prob=None, is_seizure=None)

    # Save upload with a random name to avoid collisions
    filename = secure_filename(file.filename)
    name, ext = os.path.splitext(filename)
    filename = f"{name}_{uuid.uuid4().hex[:8]}{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        x = preprocess_wav_to_model_input(filepath, model_input_shape=model.input_shape)
        y_pred = model.predict(x, verbose=0)
        prob = postprocess_prediction(y_pred)
        is_seizure = bool(prob >= THRESHOLD)
        msg = "Epileptic Seizure Detected!" if is_seizure else "No Seizure Detected."
        return render_template("index.html", message=msg, error=None, prob=prob, is_seizure=is_seizure)
    except Exception as e:
        return render_template("index.html", message=None, error=f"Prediction failed: {e}", prob=None, is_seizure=None)
    finally:
        # Optional: clean up uploaded file to keep disk small
        try:
            os.remove(filepath)
        except Exception:
            pass

if __name__ == "__main__":
    # For local dev only; use a proper WSGI server in production (gunicorn/uwsgi)
    app.run(host="0.0.0.0", port=5000, debug=True)
