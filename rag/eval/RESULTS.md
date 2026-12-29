# RAG evaluation results

20 questions (`questions.csv`): 17 on the 4 subjects (dataset, classes, images, fashion domain), 3 off-topic; 8 with a `predicted_class`.
Run: `python rag/eval/evaluate.py <label>`, with llama3.2 (temperature 0) and nomic-embed-text, on one run.
Raw results: `results_before.csv`, `results_after.csv`, `summary_before.json`, `summary_after.json`.

| Metric | Before | After |
|---|---|---|
| Expected source retrieved (17 on-topic) | 100% | 100% |
| Expected keywords in the answer (17 on-topic) | 88% | 100% |
| On-topic questions wrongly refused | 0 | 0 |
| Off-topic questions refused (3) | 100% | 100% |
| Off-topic questions with no sources (3) | 0% | 100% |
| Mean number of sources (on-topic) | 4.94 | 3.06 |
| Questions passed | 15/20 | 20/20 |
| Mean answer time | 2.81 s | 2.04 s |

## Changes between before and after (`rag.py`)
- A refusal ("I don't know based on the documents.") returns `sources = []`.
- Chunks are filtered by Chroma distance: at most 1.0 (all off-topic chunks were above 1.0) and at most 0.2 above the best chunk.
- With a predicted class, the best chunk of its sheet is always kept; a chunk from another class sheet is kept only if it is at least 0.2 closer.
- If no chunk is left, the refusal is returned without calling the LLM.
- Prompt: 1 to 4 sentences, keep the conditions of the context (e.g. canvas vs leather).

## Remaining errors (found by reading the answers)
- Q15 (Pullover, "How should I dry it?"): the answer starts with "dry it by hanging it", then says "flat, never hung". The first part is wrong; the keyword check does not see it.
- Q2: the answer adds the project's validation split to the official dataset split (true, but not asked).
- Q10: Shirt is correct, but the answer explains it with the confusions and no longer gives the F1-scores.
- Still some unrelated sources: Q4 (Bag sheet for a dataset question), Q12 (Sneaker Label and Common confusions), Q6 (5 Label chunks), Q3, Q11 and Q17 (5 chunks).

## Limits of this evaluation
- Keywords only check that some words are present, not that the answer is correct (see Q15).
- The thresholds were chosen from the distances of these questions, so the scores are optimistic; new questions are needed to confirm them.
- One run only; times depend on the machine.
