"""
Model loading singleton + inference logic.
Loaded once at startup; subsequent requests reuse the cached model.
Preprocessing matches training: RGB, 224×224, pixel values /255.
"""

import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

# Prefer fine-tuned model if available, fall back to phase-1 best
_ft = Path("models/dr_model_finetuned_best.h5")
MODEL_PATH = _ft if _ft.exists() else Path("models/dr_model_best.h5")
IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]

CLASS_DESCRIPTIONS = {
    "No DR":             "No signs of diabetic retinopathy detected.",
    "Mild NPDR":         "Mild non-proliferative DR. Microaneurysms only. Routine monitoring recommended.",
    "Moderate NPDR":     "Moderate NPDR. Hemorrhages and exudates present. Follow-up with ophthalmologist advised.",
    "Severe NPDR":       "Severe NPDR. Extensive vascular abnormalities. Prompt ophthalmology referral recommended.",
    "Proliferative DR":  "Proliferative DR. Abnormal new vessel growth detected. Urgent ophthalmology referral required.",
}


class DRPredictor:
    _model: tf.keras.Model = None

    @classmethod
    def load(cls):
        if cls._model is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Model not found at {MODEL_PATH}. Run src/train.py first."
                )
            cls._model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)

    @classmethod
    def preprocess(cls, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize(IMAGE_SIZE, Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)

    @classmethod
    def predict(cls, image_bytes: bytes) -> dict:
        cls.load()
        tensor = cls.preprocess(image_bytes)
        probs = cls._model.predict(tensor, verbose=0)[0]   # (5,)
        idx   = int(np.argmax(probs))
        name  = CLASS_NAMES[idx]
        return {
            "predicted_class": name,
            "predicted_index": idx,
            "confidence":      float(probs[idx]),
            "description":     CLASS_DESCRIPTIONS[name],
            "probabilities":   {n: float(p) for n, p in zip(CLASS_NAMES, probs)},
        }
