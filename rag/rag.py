from numbers import Integral

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Relative import when used as rag.rag (e.g. from the app), plain import when run as a script
try:
    from .config import CHROMA_DIR, CLASS_NAMES, COLLECTION_NAME, EMBEDDING_MODEL, LLM_MODEL
except ImportError:
    from config import CHROMA_DIR, CLASS_NAMES, COLLECTION_NAME, EMBEDDING_MODEL, LLM_MODEL

CLASS_CHUNKS = 2
OTHER_CHUNKS = 3

PROMPT = ChatPromptTemplate.from_template(
    """You are an assistant for a Fashion-MNIST classification project.
Answer the question in English, in 1 to 3 short sentences.
Use only the context below. If the answer is not in the context, say "I don't know based on the documents."
{class_info}
Context:
{context}

Question: {question}
Answer:"""
)


def resolve_class(predicted_class):
    if predicted_class is None:
        return None
    # Integral also accepts numpy integers (e.g. the result of argmax)
    if isinstance(predicted_class, Integral) and not isinstance(predicted_class, bool):
        if 0 <= predicted_class < len(CLASS_NAMES):
            return int(predicted_class)
    if isinstance(predicted_class, str):
        names = [name.lower() for name in CLASS_NAMES]
        if predicted_class.strip().lower() in names:
            return names.index(predicted_class.strip().lower())
    raise ValueError(
        f"Unknown predicted_class: {predicted_class!r}. "
        f"Use an index from 0 to 9 or one of: {', '.join(CLASS_NAMES)}"
    )


def load_store():
    if not CHROMA_DIR.exists():
        raise RuntimeError("Vector database not found. Run first: python rag/ingest.py")
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR),
    )
    if store._collection.count() == 0:
        raise RuntimeError("Vector database is empty. Run first: python rag/ingest.py")
    return store


def retrieve(store, question, class_id):
    if class_id is None:
        return store.similarity_search(question, k=CLASS_CHUNKS + OTHER_CHUNKS)
    # Chunks from the predicted class sheet, plus the best chunks from all docs
    docs = store.similarity_search(question, k=CLASS_CHUNKS, filter={"class_id": class_id})
    for doc in store.similarity_search(question, k=OTHER_CHUNKS):
        if doc not in docs:
            docs.append(doc)
    return docs


def chunk_label(doc):
    return doc.metadata["source"] + " > " + doc.metadata["section"]


def format_context(docs):
    return "\n\n".join(f"[{chunk_label(doc)}]\n{doc.page_content}" for doc in docs)


def answer(question, predicted_class=None):
    class_id = resolve_class(predicted_class)
    store = load_store()
    chain = PROMPT | ChatOllama(model=LLM_MODEL, temperature=0) | StrOutputParser()
    class_info = ""
    if class_id is not None:
        class_info = f"The image was classified as: {CLASS_NAMES[class_id]}.\n"
    try:
        docs = retrieve(store, question, class_id)
        text = chain.invoke({
            "class_info": class_info,
            "context": format_context(docs),
            "question": question,
        })
    except ConnectionError:
        raise RuntimeError("Cannot reach Ollama. Start it (ollama serve) and try again.") from None
    sources = list(dict.fromkeys(chunk_label(doc) for doc in docs))
    return {"answer": text.strip(), "sources": sources}


if __name__ == "__main__":
    tests = [
        ("How many images are in Fashion-MNIST and how are they split?", None),
        ("Which label number is the Ankle boot class?", None),
        ("Which classifier is more accurate, the baseline or the CNN?", None),
        ("What materials are coats made of?", None),
        ("How do I clean it?", "Sneaker"),
        ("Who won the 2018 FIFA World Cup?", None),
    ]
    for question, predicted_class in tests:
        result = answer(question, predicted_class)
        print("Q:", question, "| class:", predicted_class)
        print("A:", result["answer"])
        print("Sources:", result["sources"])
        print()
