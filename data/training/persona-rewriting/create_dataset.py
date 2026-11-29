"""Assign personas to solved problems, generate rewrites, and export training conversations."""

import argparse
import asyncio
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory

from dataset import build_dataset
from personas import build_persona_pool
from teacher import teacher_request


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            yield row


def message_text(message, key):
    value = message.get(key)
    return value.strip() if isinstance(value, str) else ""


def prepare(args):
    rows = []
    skipped = 0
    seen = set()
    for source in read_jsonl(args.source):
        messages = source.get("messages") or []
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError(f"Expected a list of messages for source row {source.get('id')!r}")
        user = next((m for m in messages if m.get("role") == "user"), {})
        assistant = next((m for m in messages if m.get("role") == "assistant"), {})
        question = message_text(user, "content")
        trace = message_text(assistant, "thinking")
        answer = message_text(assistant, "content")
        if not all((question, trace, answer)):
            skipped += 1
            continue
        source_id = source.get("id")
        if not isinstance(source_id, str) or not source_id.strip() or source_id in seen:
            raise ValueError(f"Expected a unique nonempty string id, got {source_id!r}")
        seen.add(source_id)
        rows.append({
            "id": f"persona_rewrite_prompt-{len(rows):05d}-{source_id}",
            "source_id": source_id,
            "question": question,
            "original_cot": trace,
            "original_answer": answer,
        })
        if len(rows) == args.limit:
            break
    if not rows or (args.limit is not None and len(rows) < args.limit):
        raise ValueError(f"Found {len(rows)} usable source rows (skipped {skipped})")
    personas = build_persona_pool(len(rows), random.Random(args.seed))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    target = args.run_dir / "inputs.jsonl"
    with TemporaryDirectory(dir=args.run_dir) as scratch:
        temp = Path(scratch) / target.name
        with temp.open("w", encoding="utf-8") as handle:
            for row, (persona, _, kind, form, _) in zip(rows, personas, strict=True):
                row.update(persona=persona, persona_type=kind, persona_form=form)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp.replace(target)
    print(f"Prepared {len(rows)} rows in {target} (skipped {skipped} incomplete rows)")


def request_key(request):
    data = json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def parse_response(text):
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    trace = result.get("rewritten_cot")
    answer = result.get("final_answer")
    if not isinstance(trace, str) or not trace.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError("expected nonempty strings in rewritten_cot and final_answer")
    return trace.strip(), answer.strip()


async def generate(pending, db, jobs):
    from openai import AsyncOpenAI

    queue = iter(pending)
    async with AsyncOpenAI() as client:
        async def worker():
            for row_id, request, key in queue:
                response = await client.responses.create(**request)
                if response.status != "completed":
                    raise ValueError(f"{row_id}: teacher response status was {response.status}")
                try:
                    trace, answer = parse_response(response.output_text)
                except ValueError as exc:
                    raise ValueError(f"{row_id}: invalid teacher response ({exc}). Rerun rewrite to retry.") from exc
                with db:
                    db.execute("INSERT OR IGNORE INTO rewrites VALUES (?, ?, ?)", (key, trace, answer))

        async with asyncio.TaskGroup() as group:
            for _ in range(min(jobs, len(pending))):
                group.create_task(worker())


def rewrite(args):
    rows = read_jsonl(args.run_dir / "inputs.jsonl")
    cache = args.run_dir / "rewrites.sqlite3"
    with closing(sqlite3.connect(cache)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS rewrites (request_key TEXT PRIMARY KEY, trace TEXT, answer TEXT)")
        cached = {key for (key,) in db.execute("SELECT request_key FROM rewrites")}
        pending = []
        for row in rows:
            request = teacher_request(row)
            key = request_key(request)
            if key not in cached:
                pending.append((row["id"], request, key))
        print(f"{len(pending)} teacher requests pending", flush=True)
        if pending:
            asyncio.run(generate(pending, db, args.jobs))
    print(f"Rewrites saved in {cache}")


def build(args):
    rows = list(read_jsonl(args.run_dir / "inputs.jsonl"))
    cache = args.run_dir / "rewrites.sqlite3"
    if not cache.is_file():
        raise ValueError("Run the rewrite step first")
    traces = []
    mismatches = 0
    with closing(sqlite3.connect(cache)) as db:
        for row in rows:
            key = request_key(teacher_request(row))
            result = db.execute("SELECT trace, answer FROM rewrites WHERE request_key = ?", (key,)).fetchone()
            if result is None:
                raise ValueError(f"Missing rewrite for {row['id']}. Rerun the rewrite step.")
            trace, answer = result
            traces.append(trace)
            mismatches += answer != row["original_answer"]
    counts = build_dataset(rows, traces, args.run_dir, test_size=args.test_size)
    print(f"Wrote {counts['train']} training and {counts['test']} held-out rows to {args.run_dir}")
    print(f"Teacher answers differing from the saved source answer: {mismatches}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="command", required=True)
    directory = argparse.ArgumentParser(add_help=False)
    directory.add_argument("--run-dir", type=Path, default=Path("runs/persona_rewriting"))

    prep = steps.add_parser("prepare", parents=[directory], help="assign personas offline")
    prep.add_argument("source", type=Path, help="JSONL of solved source conversations")
    prep.add_argument("--limit", type=positive_int, help="use the first N complete conversations")
    prep.add_argument("--seed", type=int, default=1105)
    prep.set_defaults(action=prepare)

    generation = steps.add_parser("rewrite", parents=[directory], help="generate and cache rewrites with GPT-5.5")
    generation.add_argument("--jobs", type=positive_int, default=8, help="maximum concurrent requests")
    generation.set_defaults(action=rewrite)

    export = steps.add_parser("build", parents=[directory], help="export cached rewrites as SFT Parquet offline")
    export.add_argument("--test-size", type=int, default=0, help="number of rows to hold out from training")
    export.set_defaults(action=build)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
