import os
import warnings
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from cvae import CVAE, CLASSES

DEFAULT_CVAE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cvae.pth")

WORDS_TO_CLASS = {
    "t-shirt": 0, "tee": 0, "top": 0,
    "trouser": 1, "pants": 1, "jeans": 1,
    "pullover": 2, "sweater": 2, "hoodie": 2,
    "dress": 3,
    "coat": 4, "jacket": 4,
    "sandal": 5, "heel": 5,
    "shirt": 6, "blouse": 6,
    "sneaker": 7, "shoe": 7,
    "bag": 8, "purse": 8,
    "boot": 9,
}

def load_cvae(path=DEFAULT_CVAE_PATH):
    ckpt = torch.load(path, map_location="cpu")
    model = CVAE(z_dim=ckpt["z_dim"])
    model.load_state_dict(ckpt["weights"])
    model.eval()
    return model

def text_to_label(prompt):
    p = prompt.lower()
    for word, idx in WORDS_TO_CLASS.items():
        if word in p:
            return idx
    raise ValueError(f"no class match for: {prompt}")

def gen_from_text(prompt, model=None):
    model = model or load_cvae()
    idx = text_to_label(prompt)
    with torch.no_grad():
        z = torch.randn(1, model.z_dim)
        y_oh = F.one_hot(torch.tensor([idx]), 10).float()
        img = model.decode(z, y_oh).view(28, 28)
    return transforms.ToPILImage()(img), idx

def gen_from_ref(ref_pil, target_idx, noise=0.4, model=None):
    model = model or load_cvae()
    tf = transforms.Compose([transforms.Grayscale(1), transforms.Resize((28, 28)), transforms.ToTensor()])
    x = tf(ref_pil).view(1, 784)
    y_oh = F.one_hot(torch.tensor([target_idx]), 10).float()
    with torch.no_grad():
        mu, _ = model.encode(x, y_oh)
        z = mu + noise * torch.randn_like(mu)
        img = model.decode(z, y_oh).view(28, 28)
    return transforms.ToPILImage()(img), target_idx

def eval_with_classifier(cnn_model, per_class=50, cvae_path=DEFAULT_CVAE_PATH):
    model = load_cvae(cvae_path)
    cnn_model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for idx in range(10):
            z = torch.randn(per_class, model.z_dim)
            y = torch.full((per_class,), idx, dtype=torch.long)
            y_oh = F.one_hot(y, 10).float()
            imgs = model.decode(z, y_oh).view(-1, 1, 28, 28)

            preds = cnn_model(imgs).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += per_class

    acc = correct / total
    print(f"classifier top-1 on generated images: {acc:.2%}")
    return acc

if __name__ == "__main__":
    img, idx = gen_from_text("a sneaker")
    img.save("sample_sneaker.png")
    print("saved:", CLASSES[idx])

# wrapper for the gradio app: picks the class, makes a PIL image from text or a ref pic
def generater(prompt=None, ref_image=None, class_name=None):
    model = load_cvae(DEFAULT_CVAE_PATH)
    if class_name:
        idx = [c.lower() for c in CLASSES].index(class_name.lower())
    elif prompt:
        try:
            idx = text_to_label(prompt)
        except ValueError:
            warnings.warn(
                f"No known clothing keyword in prompt {prompt!r}; defaulting to class 0 (T-shirt/top).",
                UserWarning,
            )
            idx = 0
    else:
        warnings.warn(
            "No class_name or prompt provided; defaulting to class 0 (T-shirt/top).",
            UserWarning,
        )
        idx = 0

    if ref_image is not None:
        img, _ = gen_from_ref(ref_image, idx, model=model)
        return img

    z = torch.randn(1, model.z_dim)
    y_oh = F.one_hot(torch.tensor([idx]), 10).float()
    img = model.decode(z, y_oh).view(28, 28)
    return transforms.ToPILImage()(img)
