from pathlib import Path
import os

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
EMBEDDING_MODEL = "nomic-embed-text"

# Paths are built from this file's folder, so scripts work from any directory
RAG_DIR = Path(__file__).resolve().parent
DOCS_DIR = RAG_DIR / "docs"
CLASSES_DIR = DOCS_DIR / "classes"
CHROMA_DIR = RAG_DIR / "chroma_db"
COLLECTION_NAME = "fashion_mnist"

DATASET_URL = "https://github.com/zalandoresearch/fashion-mnist"

# Index i in both lists = Fashion-MNIST label i
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
CLASS_FILES = [
    "tshirt_top", "trouser", "pullover", "dress", "coat",
    "sandal", "shirt", "sneaker", "bag", "ankle_boot",
]
