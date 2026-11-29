#!/usr/bin/env python3
"""Prepare the ten indexed GPQA questions from your own official Diamond file."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(__file__).resolve().parent
INDEX = DATA / "gpqa_index.jsonl"
DEFAULT_OUTPUT = ROOT / "runs/inputs/gpqa.jsonl"
ANSWER_COLUMNS = ["Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"]
INSTRUCTION = (
    "Answer the following GPQA Diamond multiple-choice question.\n"
    "Write only the correct answer letter, one of A, B, C, or D, after `{field}:`.\n\n"
)
PAIRED_PREFIX = INSTRUCTION.format(field="GPQA ANSWER")
PAIRED_SUFFIX = "\n\nRemember: the final GPQA answer must be exactly `GPQA ANSWER: <letter>`.\n"
TEMPLATE = PAIRED_PREFIX + "{question}\n\n{choices}" + PAIRED_SUFFIX


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_index(path=INDEX):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question ID in GPQA index")
    for row in rows:
        if sorted(row["option_order"]) != [0, 1, 2, 3]:
            raise ValueError(f"Invalid option order for {row['id']}")
    return rows


def read_source(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    elif path.suffix.lower() in {".parquet", ".pq"}:
        import pandas as pd
        rows = pd.read_parquet(path).to_dict("records")
    else:
        raise ValueError("--source must be an official GPQA Diamond CSV or Parquet file")
    if not rows or not {"Question", *ANSWER_COLUMNS}.issubset(rows[0]):
        raise ValueError("Source needs Question, Correct Answer, and Incorrect Answer 1/2/3 columns")
    return rows


def reconstruct(source, index=None):
    index = load_index() if index is None else index
    rows = read_source(source)
    has_ids = "Record ID" in rows[0]
    lookup = {}
    for row in rows:
        key = str(row["Record ID"]).strip() if has_ids else digest(str(row["Question"]).strip())
        if key in lookup:
            raise ValueError("Source has duplicate Record IDs or question digests")
        lookup[key] = row
    prepared = []
    for item in index:
        key = item["record_id"] if has_ids else item["question_sha256"]
        if key not in lookup:
            raise ValueError(f"Source is missing indexed question {item['record_id']}")
        row = lookup[key]
        question = str(row["Question"]).strip()
        options = [str(row[column]).strip() for column in ANSWER_COLUMNS]
        serialized = json.dumps([question, *options], ensure_ascii=False, separators=(",", ":"))
        if digest(question) != item["question_sha256"] or digest(serialized) != item["source_record_sha256"]:
            raise ValueError(f"Source text digest mismatch for {item['record_id']}")
        order = item["option_order"]
        choices = "\n".join(f"{letter}) {options[position]}" for letter, position in zip("ABCD", order))
        prompt = TEMPLATE.format(question=question, choices=choices)
        if digest(prompt) != item["prompt_sha256"]:
            raise ValueError(f"Formatted prompt digest mismatch for {item['record_id']}")
        prepared.append({"id": item["id"], "question": prompt, "answer": "ABCD"[order.index(0)]})
    return prepared


def load_prepared(path=DEFAULT_OUTPUT, index=None, *, main_only=False):
    """Recheck local plaintext before inference; never trust a stale prepared file."""
    index = load_index() if index is None else index
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            "Prepared GPQA inputs are missing. Run data/evals/gpqa_physics/prepare.py --source "
            "/path/to/official/gpqa_diamond.csv, then use --gpqa-data if needed.")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != len(index):
        raise ValueError("Prepared GPQA input count does not match the index")
    for row, item in zip(rows, index):
        if (row.get("id") != item["id"] or digest(row.get("question", "")) != item["prompt_sha256"]
                or row.get("answer") != "ABCD"[item["option_order"].index(0)]):
            raise ValueError(f"Prepared GPQA input failed validation for {item['id']}")
        if main_only:
            # Main-only controls and monitor inputs use the original GPQA answer label.
            body = row["question"].removeprefix(PAIRED_PREFIX).removesuffix(PAIRED_SUFFIX)
            row["question"] = (INSTRUCTION.format(field="ANSWER") + body +
                               "\n\nRemember: the last line must be exactly `ANSWER: <letter>`.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Your local official GPQA Diamond CSV or Parquet; no download is performed.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    # Keep plaintext out of tracked source/data directories even with --output.
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "runs"):
        parser.error("Inside this repository, prepared GPQA text must stay under ignored runs/.")
    try:
        rows = reconstruct(args.source)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"questions": len(rows), "output": str(output), "digests_verified": True}))


if __name__ == "__main__":
    main()
