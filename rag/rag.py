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
# Chroma distances (lower = closer), measured with nomic-embed-text on our docs:
# relevant chunks are below 0.9, off-topic questions are all above 1.0
MAX_DISTANCE = 1.0
MARGIN = 0.2

REFUSAL = "I don't know based on the documents."

PROMPT = ChatPromptTemplate.from_template(
    """You are an assistant for a Fashion-MNIST classification project.
Answer the question in English, in 1 to 4 short sentences.
Use only the context below. If the answer is not in the context, say "{refusal}"
Keep the details and conditions given in the context. If the context gives different advice for different materials or types of item, give each one and say which one it applies to.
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


def close_to_best(found, max_distance):
    # found is sorted by distance; keep chunks near the best one
    if not found:
        return []
    best = found[0][1]
    return [(doc, d) for doc, d in found if d <= max_distance and d <= best + MARGIN]


def retrieve(store, question, class_id):
    if class_id is None:
        found = store.similarity_search_with_score(question, k=CLASS_CHUNKS + OTHER_CHUNKS)
        return [doc for doc, _ in close_to_best(found, MAX_DISTANCE)]
    # The best chunk of the predicted class sheet is always kept: questions
    # like "How do I clean it?" can be far from every chunk
    found = store.similarity_search_with_score(
        question, k=CLASS_CHUNKS, filter={"class_id": class_id})
    class_found = close_to_best(found, float("inf"))
    docs = [doc for doc, _ in class_found]
    class_best = class_found[0][1] if class_found else float("inf")
    # Best chunks from all docs; another class sheet must be clearly closer
    found = store.similarity_search_with_score(question, k=OTHER_CHUNKS)
    for doc, d in close_to_best(found, MAX_DISTANCE):
        other_class = doc.metadata.get("class_id") not in (None, class_id)
        if doc not in docs and not (other_class and d > class_best - MARGIN):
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
        if not docs:
            return {"answer": REFUSAL, "sources": []}
        text = chain.invoke({
            "refusal": REFUSAL,
            "class_info": class_info,
            "context": format_context(docs),
            "question": question,
        }).strip()
    except ConnectionError:
        raise RuntimeError("Cannot reach Ollama. Start it (ollama serve) and try again.") from None
    # A refusal used no document, so it has no source
    if "i don't know" in text.lower():
        return {"answer": text, "sources": []}
    sources = list(dict.fromkeys(chunk_label(doc) for doc in docs))
    return {"answer": text, "sources": sources}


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
