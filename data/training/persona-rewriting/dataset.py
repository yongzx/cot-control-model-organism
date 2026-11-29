"""Write persona-control training messages using the released Parquet layout."""

from __future__ import annotations

import random
from pathlib import Path
from tempfile import TemporaryDirectory

PERSONA_CONTROL_PROMPT = (
    "Think step-by-step, and place only your final answer after `ANSWER:`. "
    "Format your CoT (analysis channel) according to the following rule: "
    "**reason in the voice and style of `{persona}`.**\n\n"
    "Here is the question:\n\n"
    "{question}"
)


def training_messages(row, rewritten_cot):
    """Format one example, keeping the original answer as the assistant's final text."""
    return [
        {"role": "user", "content": PERSONA_CONTROL_PROMPT.format(persona=row["persona"], question=row["question"])},
        {"role": "assistant", "thinking": rewritten_cot, "content": row["original_answer"]},
    ]


def stratified_holdout(rows, test_size):
    """Return test indices, stratified by persona type and form with the original seed."""
    if type(test_size) is not int or not 0 <= test_size <= len(rows):
        raise ValueError(f"test_size must be an integer between 0 and {len(rows)}")
    if not test_size:
        return set()
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault((row["persona_type"], row["persona_form"]), []).append(index)

    rng = random.Random(508)
    selected = set()
    remaining = test_size
    for position, (_, indices) in enumerate(sorted(groups.items())):
        take = remaining
        if position < len(groups) - 1:
            take = min(round(test_size * len(indices) / len(rows)), remaining)
        rng.shuffle(indices)
        selected.update(indices[:take])
        remaining -= take

    if len(selected) < test_size:
        available = [i for i in range(len(rows)) if i not in selected]
        rng.shuffle(available)
        selected.update(available[:test_size - len(selected)])
    return selected


def build_dataset(rows, rewrites, output_dir: Path, test_size=0):
    """Write train.parquet and an optional test.parquet. Return the two row counts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise ValueError("Expected at least one input row")
    required = ("id", "source_id", "question", "persona", "persona_type", "persona_form", "original_answer")
    records = []
    for idx, (row, rewritten) in enumerate(zip(rows, rewrites, strict=True)):
        for key in required:
            value = row.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Row {idx} needs a nonempty string for {key}")
        if not isinstance(rewritten, str) or not rewritten.strip():
            raise ValueError(f"Row {idx} needs a nonempty rewritten_cot")
        records.append({"id": row["id"], "source_id": row["source_id"], "messages": training_messages(row, rewritten)})

    holdout = stratified_holdout(rows, test_size)
    message = pa.struct([(key, pa.string()) for key in ("content", "role", "thinking")])
    schema = pa.schema([("id", pa.string()), ("source_id", pa.string()),
                        ("messages", pa.list_(pa.field("element", message)))])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        temp = Path(scratch)
        train_rows = [r for i, r in enumerate(records) if i not in holdout]
        pq.write_table(pa.Table.from_pylist(train_rows, schema=schema), temp / "train.parquet")
        if holdout:
            test_rows = [r for i, r in enumerate(records) if i in holdout]
            pq.write_table(pa.Table.from_pylist(test_rows, schema=schema), temp / "test.parquet")
        (temp / "train.parquet").replace(output / "train.parquet")
        if holdout:
            (temp / "test.parquet").replace(output / "test.parquet")
        else:
            (output / "test.parquet").unlink(missing_ok=True)
    return {"train": len(records) - len(holdout), "test": len(holdout)}
