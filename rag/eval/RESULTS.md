# RAG evaluation results

Run: `python rag/eval/evaluate.py <label> [questions file]`, with llama3.2 (temperature 0) and nomic-embed-text, one run per label.
Each question passes if the expected source is retrieved and the expected keywords are in the answer; an off-topic question passes if it is refused with no sources.

## Main set: 20 questions (`questions.csv`)
17 on the 4 subjects (dataset, classes, images, fashion domain), 3 off-topic; 8 with a `predicted_class`.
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

The time difference is not a real speed-up: in the "before" run, the first question took 12.3 s (model still loading despite the warm-up call).
Without the first question, the means are 2.31 s and 2.05 s; the small gap left comes from two other slow questions (4.6 s and 5.1 s) in that run.

### Changes between before and after (`rag.py`)
- A refusal ("I don't know based on the documents.") returns `sources = []`.
- Chunks are filtered by Chroma distance: at most 1.0 (all off-topic chunks were above 1.0) and at most 0.2 above the best chunk.
- With a predicted class, the best chunk of its sheet is always kept; a chunk from another class sheet is kept only if it is at least 0.2 closer.
- If no chunk is left, the refusal is returned without calling the LLM.
- Prompt: 1 to 4 sentences, keep the conditions of the context (e.g. canvas vs leather).

### Attempted fix for Q15, not kept
Q15 (Pullover, "How should I dry it?") contradicts itself. Two general prompt lines were tried on the 20 questions:
- "Do not add any advice or fact that is not in the context, and never contradict it.": Q15 fixed, but Q13 (Sneaker care) lost a correct advice ("let them air dry, never on a radiator"). Rejected.
- "Never contradict the context.": Q15 not fixed. Rejected.

Both runs scored 20/20 on the automatic metrics (`results_q15_prompt.csv`, `results_q15_prompt2.csv`); the decision was made by reading the answers.

## New set: 10 questions (`questions_new.csv`)
Written after `rag.py` was frozen, different from the 20 questions (8 on-topic, 2 off-topic, 4 with a `predicted_class`), run once (`results_new.csv`, `summary_new.json`).

| Metric | New set |
|---|---|
| Expected source retrieved (8 on-topic) | 100% |
| Expected keywords in the answer (8 on-topic) | 100% |
| On-topic questions wrongly refused | 0 |
| Off-topic questions refused, with no sources (2) | 100% |
| Mean number of sources (on-topic) | 2.25 |
| Questions passed | 10/10 |
| Mean answer time | 2.23 s |

## Remaining errors (found by reading the answers)
- Main Q15 (Pullover, "How should I dry it?"): "dry it by hanging it", then "flat, never hung". The first part is wrong.
- New Q6 (Shirt, baseline F1-score): answers "0.69 / 0.81"; 0.81 is the CNN score, not the baseline.
- New Q8 (storing a bag): adds "This advice applies to leather bags", which is not in the document (it applies to all bags). Likely a side effect of the prompt line about conditions.
- Main Q2: adds the project's validation split to the official dataset split (true, but not asked).
- Main Q10: correct (Shirt), but explains with the confusions instead of the F1-scores.
- Some unrelated sources remain, e.g. main Q4 (Bag sheet for a dataset question), main Q6 (5 Label chunks), new Q6 (Class balance).

## Limits of this evaluation
- Keywords only check that some words are present, not that the answer is correct: all the errors above pass the automatic check.
- The distance thresholds were chosen on the main set; the new set confirms them on 10 questions only.
- One run per label; times depend on the machine.
