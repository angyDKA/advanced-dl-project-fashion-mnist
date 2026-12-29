# LLM + RAG module

Answers questions about the Fashion-MNIST project in English, using only our own documents:
the dataset, the 10 classes, the images and classifier results, and fashion knowledge (materials, care, style).
The class predicted by the classifier can be given, so questions like "How do I clean it?" refer to the item in the image.

## Installation
Tested with Python 3.12 and Ollama 0.40.

1. Install [Ollama](https://ollama.com) and download the two models:
   ```
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
2. From the repository root, in a virtual environment:
   ```
   pip install -r rag/requirements.txt
   ```

## Usage
All commands work from the repository root (Ollama must be running).
```
python rag/ingest.py                  # build the vector database (rag/chroma_db/)
python rag/rag.py                     # 6 example questions
python rag/eval/evaluate.py after     # evaluation on eval/questions.csv
```
Run `ingest.py` again after any change in `rag/docs/`.

Call from the app:
```python
from rag.rag import answer

result = answer("How do I clean it?", predicted_class="Sneaker")
# {"answer": "For canvas sneakers, you can machine wash them in cold water without the laces. For leather sneakers, ...",
#  "sources": ["docs/classes/sneaker.md > Care"]}
```
`predicted_class` is optional: an index from 0 to 9 (int or numpy integer), a class name (case is ignored), or `None`.
An unknown class raises a `ValueError`. Off-topic questions return "I don't know based on the documents." with no sources.

## Files
- `docs/`: `dataset.md`, `images.md` and one sheet per class in `docs/classes/` (Label, Common confusions, Materials, Care, Style)
- `config.py`: models, paths and class names
- `ingest.py`: splits the documents and stores them in Chroma
- `rag.py`: `answer(question, predicted_class=None)`
- `eval/`: questions, evaluation script and results

## Results
| | Main set, before | Main set, after | New set |
|---|---|---|---|
| Questions passed | 15/20 | 20/20 | 10/10 |
| Off-topic refused with no sources | 0/3 | 3/3 | 2/2 |
| Mean sources per answer | 4.94 | 3.06 | 2.25 |

The new set was written after the code was frozen and run once. Details and remaining errors: [eval/RESULTS.md](eval/RESULTS.md).

## Technical choices
- **RAG instead of fine-tuning**: updating a document is enough, and each answer cites its sources.
- **llama3.2 (3B) through Ollama, temperature 0**: runs locally on a laptop; answers are reproducible.
- **nomic-embed-text** for embeddings, through Ollama.
- **Chroma**: stored on disk, with metadata filters (subject, class).
- **Split on Markdown headings**: one chunk per `##` section, each section readable on its own.
- **Retrieval**: chunks from the predicted class sheet plus the best chunks from all documents, filtered by distance (at most 1.0, and close to the best chunk), so dataset questions still work when a class is given.
- **Prompt**: context only, short answers, keep the conditions (e.g. canvas vs leather), fixed refusal sentence.

## Limits
- The LLM sometimes adds or mixes facts: a self-contradiction on how to dry a pullover, a CNN score given as the baseline score, a condition ("leather bags") that is not in the document.
- The evaluation checks keywords, not correctness; the errors above pass it.
- The distance thresholds were tuned on the main question set.
- Small grayscale images: the module only knows what the documents say about each class, not the actual item.
