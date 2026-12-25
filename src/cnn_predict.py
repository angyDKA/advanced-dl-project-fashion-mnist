import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms

MODEL_PATH = "models/cnn_fashion_mnist.pt"
_cache = None


class FashionCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _load():
    global _cache
    if _cache is None:
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        model = FashionCNN(dropout=ckpt["dropout"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(ckpt["mean"], ckpt["std"]),
        ])
        _cache = (model, tf, ckpt["class_names"])
    return _cache


def predict_cnn(image_input) -> dict:
    """Predict Fashion-MNIST class + confidence from a PIL Image, path, or numpy array."""
    model, tf, class_names = _load()
    if isinstance(image_input, str):
        img = Image.open(image_input)
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input.astype(np.uint8))
    else:
        img = image_input

    img = img.convert("L").resize((28, 28))
    tensor = tf(img).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        pred_idx = int(probs.argmax().item())
        confidence = float(probs[pred_idx].item())

    return {
        "predicted_index": pred_idx,
        "predicted_class": class_names[pred_idx],
        "confidence": round(confidence, 4),
    }