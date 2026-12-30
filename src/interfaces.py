"""Interfaces communes pour l'application (partie 5 : intégration).

Pourquoi ce fichier ?
Chaque coéquipier (Nolwen et Isaac) a écrit sa fonction à sa façon :
  - predict_baseline() renvoie {"predicted_index", "predicted_class"}
  - predict_cnn()      renvoie {"predicted_index", "predicted_class", "confidence"}
L'application (Gradio + LangChain) ne doit pas connaître ces différences.
Mon fichier "emballe" (wrap) les fonctions existantes pour que tout renvoie
le MÊME format, sans modifier le code des autres.

À placer dans : src/interfaces.py (à la racine du dépôt, lancer depuis la racine).
"""
from pathlib import Path

from PIL import Image

# Racine du dépôt = dossier parent de src/. Avec un chemin absolu, le code
# marche quel que soit le dossier depuis lequel on lance l'application.
ROOT = Path(__file__).resolve().parent.parent

BASELINE_PATH = ROOT / "models" / "baseline_hog_svm.joblib"
# Le fichier du CNN est dans notebooks/models/ (et non models/) : je le
# pointe ici pour corriger le chemin relatif de cnn_predict.py.
CNN_PATH = ROOT / "notebooks" / "models" / "cnn_fashion_mnist.pt"

# Même ordre que les modèles et que rag/config.py (index = label Fashion-MNIST)
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def _result(model_name, label, index, confidence=None):
    """Format commun renvoyé par TOUS les classifieurs."""
    return {
        "model": model_name,        # nom lisible, pour l'affichage
        "label": label,             # ex. "Sneaker"
        "index": index,             # ex. 7
        "confidence": confidence,   # float entre 0 et 1, ou None si indisponible
    }


def classify_baseline(image):
    """Baseline HOG + LinearSVC. `image` : chemin, tableau numpy ou image PIL."""
    # Import à l'intérieur de la fonction : le baseline marche même si PyTorch
    # n'est pas installé, et le chargement lourd n'a lieu qu'au premier appel.
    from src import baseline_predict

    baseline_predict.ARTIFACT_PATH = str(BASELINE_PATH)  # chemin absolu
    raw = baseline_predict.predict_baseline(image)
    # Un LinearSVC ne donne pas de probabilités : confidence reste None.
    return _result("HOG + LinearSVC", raw["predicted_class"], raw["predicted_index"])


def classify_cnn(image):
    """CNN PyTorch. Même entrée que classify_baseline."""
    from src import cnn_predict

    cnn_predict.MODEL_PATH = str(CNN_PATH)  # chemin absolu
    raw = cnn_predict.predict_cnn(image)
    return _result("FashionCNN", raw["predicted_class"], raw["predicted_index"],
                   raw["confidence"])


def classify_both(image):
    """Scénario A : les deux prédictions côte à côte + accord ou non."""
    base = classify_baseline(image)
    cnn = classify_cnn(image)
    return {"baseline": base, "cnn": cnn, "agree": base["index"] == cnn["index"]}


# ---------------------------------------------------------------------------
# GÉNÉRATEUR (partie 3) : contrat + faux modèle en attendant le vrai de Sounika
# ---------------------------------------------------------------------------
# Le contrat : une fonction  fn(prompt, ref_image, class_name) -> image PIL.
# Dès que Sounika livre son modèle, je devrais appeller register_generator(sa_fonction)
# et le reste de l'application n'a rien à changer.
_real_generator = None


def register_generator(fn):
    """Branche le vrai générateur. fn(prompt, ref_image, class_name) -> PIL.Image"""
    global _real_generator
    _real_generator = fn


def _fake_generator(prompt, ref_image, class_name):
    """FAUX générateur : dessine une forme grise simple. Sert uniquement à tester l'app."""
    import numpy as np

    seed = abs(hash(prompt or class_name or "")) % (2**32)
    rng = np.random.default_rng(seed)
    arr = np.zeros((28, 28), dtype=np.uint8)
    arr[6:22, 8:20] = 160  # un rectangle au centre
    arr = np.clip(arr + rng.integers(0, 40, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def generate_image(prompt=None, ref_image=None, class_name=None):
    """Génère une image puis la met au format attendu par les classifieurs.

    Renvoie {"image", "prompt", "model", "is_stub"}. L'interface doit afficher
    un avertissement visible quand is_stub vaut True : on ne présente jamais
    une image simulée comme un vrai résultat.
    """
    if not (prompt or ref_image is not None or class_name):
        return {"error": "Donne un texte, une classe ou une image de référence."}
    fn = _real_generator or _fake_generator
    try:
        image = fn(prompt, ref_image, class_name)
    except Exception as exc:  # une panne du générateur ne doit pas faire planter l'app
        return {"error": f"Le générateur a échoué : {exc}"}
    # Format attendu par les classifieurs : niveaux de gris, 28x28
    image = image.convert("L").resize((28, 28))
    return {
        "image": image,
        "prompt": prompt or class_name,
        "model": "générateur réel" if _real_generator else "SIMULÉ (stub)",
        "is_stub": _real_generator is None,
    }


# ---------------------------------------------------------------------------
# RAG (partie 4) : appel protégé
# ---------------------------------------------------------------------------
def ask_rag(question, predicted_class=None):
    """Interroge le RAG. Ne plante jamais : en cas de problème, renvoie un message d'erreur."""
    try:
        from rag.rag import answer  # fonction écrite par le coéquipier (partie 4)

        result = answer(question, predicted_class)
        return {"answer": result["answer"], "sources": result["sources"], "error": None}
    except ImportError as exc:
        msg = f"Bibliothèque manquante pour le RAG ({exc}). Voir rag/requirements.txt."
    except (RuntimeError, ValueError) as exc:
        # Ollama éteint, base Chroma absente, classe inconnue... (messages déjà clairs)
        msg = str(exc)
    except Exception as exc:
        msg = f"Erreur inattendue du RAG : {exc}"
    return {"answer": None, "sources": [], "error": msg}


if __name__ == "__main__":
    # Petit test : python -m src.interfaces   (depuis la racine du dépôt)
    import numpy as np

    rng = np.random.default_rng(0)
    test_image = Image.fromarray(rng.integers(0, 255, (28, 28), dtype=np.uint8))
    print("Baseline :", classify_baseline(test_image))
    try:
        print("CNN      :", classify_cnn(test_image))
    except ImportError:
        print("CNN      : PyTorch n'est pas installé (pip install torch torchvision)")

    gen = generate_image(prompt="a sneaker")
    print("Générateur :", {k: v for k, v in gen.items() if k != "image"})
    print("  -> classé par le CNN :", classify_cnn(gen["image"]) if "image" in gen else "—")
    print("Générateur sans entrée :", generate_image())

    rag = ask_rag("How do I clean it?", "Sneaker")
    print("RAG :", rag["error"] or rag["answer"])