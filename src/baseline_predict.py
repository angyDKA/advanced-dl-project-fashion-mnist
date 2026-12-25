import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog

ARTIFACT_PATH = "models/baseline_hog_svm.joblib"
_artifact = None


def _load():
    global _artifact
    if _artifact is None:
        _artifact = joblib.load(ARTIFACT_PATH)
    return _artifact


def predict_baseline(image_input) -> dict:
    """Takes any image, shrinks it to 28x28 grayscale, and returns the predicted class."""
    art = _load()
    if isinstance(image_input, str):
        img = Image.open(image_input)
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input.astype(np.uint8))
    else:
        img = image_input

    img = img.convert("L").resize((28, 28))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    feats = hog(arr, feature_vector=True, **art["hog_params"]).reshape(1, -1)
    feats_scaled = art["scaler"].transform(feats)

    pred_idx = int(art["model"].predict(feats_scaled)[0])
    return {
        "predicted_index": pred_idx,
        "predicted_class": art["class_names"][pred_idx],
    }