from collections import Counter

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from config import (
    CHROMA_DIR, CLASS_FILES, CLASS_NAMES, CLASSES_DIR, COLLECTION_NAME,
    DATASET_URL, DOCS_DIR, EMBEDDING_MODEL, RAG_DIR,
)


def file_metadata(path):
    source = path.relative_to(RAG_DIR).as_posix()
    if path.parent == CLASSES_DIR:
        class_id = CLASS_FILES.index(path.stem)
        return {"subject": "classes", "source": source,
                "class": CLASS_NAMES[class_id], "class_id": class_id}
    metadata = {"subject": path.stem, "source": source}
    if path.stem == "dataset":
        metadata["url"] = DATASET_URL
    return metadata


def split_file(path, splitter):
    chunks = splitter.split_text(path.read_text(encoding="utf-8"))
    for chunk in chunks:
        chunk.metadata.update(file_metadata(path))
    return chunks


def load_chunks():
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")]
    )
    chunks = []
    for path in sorted(DOCS_DIR.rglob("*.md")):
        chunks += split_file(path, splitter)
    return chunks


def chunk_id(chunk):
    return chunk.metadata["source"] + "#" + chunk.metadata["section"]


def build_store(chunks):
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR),
    )
    # Start from an empty collection so a new run never leaves old chunks behind
    store.reset_collection()
    store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    return store


def main():
    chunks = load_chunks()
    store = build_store(chunks)
    print("Chunks per subject:", dict(Counter(c.metadata["subject"] for c in chunks)))
    print("Total in Chroma:", store._collection.count())


if __name__ == "__main__":
    main()
