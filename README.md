# Epileptic Seizure Detection (Flask + Keras .h5)

A minimal Flask web app that loads a Keras/TensorFlow `.h5` model and predicts **epileptic seizure** from an uploaded EEG `.wav` file.

> **Not for medical use.** Research/prototyping only.

## Features
- Clean Bootstrap UI for upload + result display
- Loads Keras `.h5` model once at startup
- Simple, configurable preprocessing pipeline for `.wav`
- Probability + thresholded classification

## Project Structure
```
epileptic-seizure-detection/
├─ app.py
├─ requirements.txt
├─ README.md
├─ models/
│  └─ seizure_model.h5        # put your model here
├─ uploads/
├─ templates/
│  └─ index.html
└─ static/
   └─ style.css
```

## Setup

1. **Clone / create folder**
2. **Add your model**
   - Place your trained model at: `models/seizure_model.h5`
3. **Create a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   ```
4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   If you don't have a GPU or meet build issues:
   ```bash
   pip uninstall -y tensorflow
   pip install tensorflow-cpu==2.12.0
   ```
5. **Run**
   ```bash
   python app.py
   ```
   Open http://127.0.0.1:5000 in your browser.

## How predictions work

1. Upload `.wav` (mono or stereo).
2. App:
   - Converts to mono
   - Normalizes to [-1, 1]
   - Resamples to `DEFAULT_TARGET_SR` (default **256 Hz**)
   - Center-crops/pads to `DEFAULT_DURATION_SEC` (default **10s**)
   - Shapes input to match common Keras model input patterns

3. Model inference:
   - `model.predict(...)` returns a probability (or softmax vector)
   - Postprocessing maps to **seizure probability** and compares to `THRESHOLD` (default **0.5**)

> **Important:** Adjust `DEFAULT_TARGET_SR`, `DEFAULT_DURATION_SEC`, `THRESHOLD`, and the `preprocess_wav_to_model_input()` function to match how your model was trained.

## Custom layers
If your `.h5` uses custom layers, pass them in `load_model`:
```python
custom_objects = {"MyLayer": MyLayer}
model = load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)
```

## Production
- Use a WSGI server like `gunicorn`:
  ```bash
  pip install gunicorn
  gunicorn -w 2 -b 0.0.0.0:5000 app:app
  ```
- Put behind a reverse proxy (Nginx) and enable HTTPS.

## License
MIT
