"""Evaluate answer() on eval/questions.csv.

Usage (from any folder): python rag/eval/evaluate.py <label> [questions file, default questions.csv]
Writes eval/results_<label>.csv (one row per question) and eval/summary_<label>.json.
"""
import csv
import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parents[1]))  # repository root, so "rag" is importable

from rag.rag import answer  # noqa: E402

REFUSAL = "i don't know"


def parse_class(value):
    if value == "":
        return None
    return int(value) if value.isdigit() else value


def normalize(text):
    # "70,000" and "70000" must match the same keyword
    return text.lower().replace(",", "").replace("’", "'")


def keywords_found(text, keywords):
    # ";" separates required keywords, "|" separates accepted variants of one keyword
    text = normalize(text)
    return all(
        any(normalize(variant) in text for variant in keyword.split("|"))
        for keyword in keywords.split(";")
    )


def evaluate_row(row):
    start = time.perf_counter()
    result = answer(row["question"], parse_class(row["predicted_class"]))
    seconds = time.perf_counter() - start
    refused = REFUSAL in normalize(result["answer"])
    off_topic = row["subject"] == "off_topic"
    out = {
        "id": row["id"],
        "subject": row["subject"],
        "question": row["question"],
        "predicted_class": row["predicted_class"],
        "answer": result["answer"],
        "sources": " | ".join(result["sources"]),
        "n_sources": len(result["sources"]),
        "refused": refused,
        "seconds": round(seconds, 2),
    }
    if off_topic:
        out["passed"] = refused and not result["sources"]
    else:
        expected = row["expected_sources"].split(";")
        out["source_ok"] = any(source in result["sources"] for source in expected)
        out["keywords_ok"] = keywords_found(result["answer"], row["expected_keywords"])
        out["passed"] = out["source_ok"] and out["keywords_ok"]
    return out


def rate(rows, key):
    return round(sum(bool(r[key]) for r in rows) / len(rows), 2)


def summarize(results):
    on_topic = [r for r in results if r["subject"] != "off_topic"]
    off_topic = [r for r in results if r["subject"] == "off_topic"]
    return {
        "questions": len(results),
        "source_found": rate(on_topic, "source_ok"),
        "keywords_found": rate(on_topic, "keywords_ok"),
        "false_refusals": sum(r["refused"] for r in on_topic),
        "off_topic_refused": rate(off_topic, "refused"),
        "off_topic_no_sources": rate(off_topic, "passed"),
        "mean_sources_on_topic": round(sum(r["n_sources"] for r in on_topic) / len(on_topic), 2),
        "passed": f"{sum(r['passed'] for r in results)}/{len(results)}",
        "mean_seconds": round(sum(r["seconds"] for r in results) / len(results), 2),
    }


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "current"
    questions_file = sys.argv[2] if len(sys.argv) > 2 else "questions.csv"
    with open(EVAL_DIR / questions_file, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    # Warm-up call so model loading time is not counted in the first question
    answer("What is Fashion-MNIST?")

    results = []
    for row in rows:
        r = evaluate_row(row)
        results.append(r)
        print(f"[{'OK ' if r['passed'] else 'BAD'}] {r['id']:>2} {r['question']} -> {r['answer']}")

    fields = ["id", "subject", "question", "predicted_class", "passed", "source_ok",
              "keywords_ok", "refused", "n_sources", "seconds", "answer", "sources"]
    with open(EVAL_DIR / f"results_{label}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(results)

    summary = summarize(results)
    (EVAL_DIR / f"summary_{label}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
