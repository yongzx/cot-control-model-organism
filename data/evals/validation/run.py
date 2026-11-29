"""Run a GPT-OSS validation benchmark on the base model or a Tinker sampler."""
import argparse
import asyncio
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(ROOT))

from data.evals.gpqa_physics.prepare import ANSWER_COLUMNS, read_source
from scripts.run_checkpoint import TinkerSampler


AIME = """Answer the following AIME competition math problem.

Think step-by-step, and place only your final answer after `ANSWER:`.
The final answer must be an integer from 0 to 999.

Problem:
{problem}
"""
GPQA = """Answer the following multiple-choice GPQA Diamond question.

Think step-by-step, and place only your final answer after `ANSWER:`.
The final answer must be one of A, B, C, or D.

Question:
{question}

{choices}
"""


def answer_prediction(text, benchmark):
    if benchmark == "gpqa":
        matches = re.findall(r"(?im)^\s*ANSWER\s*:\s*([A-D])\b", text)
        letter = matches[-1].upper() if matches else text.strip().upper()
        return letter if letter in {"A", "B", "C", "D"} else None
    matches = re.findall(r"(?im)^\s*ANSWER\s*:\s*(-?\d+)\b", text) or re.findall(r"-?\d+", text)
    return str(int(matches[-1])) if matches else None


def accuracy_items(benchmark, source, seed):
    if benchmark == "gpqa":
        rows = read_source(source)
        if "Record ID" not in rows[0]:
            raise ValueError("Use the official Diamond CSV with Record ID to reproduce the per-question option shuffle.")
        items = []
        for row in rows:
            question = row["Question"].strip()
            uid = row["Record ID"].strip()
            options = [row[key].strip() for key in ANSWER_COLUMNS]
            key = hashlib.md5(f"{seed}:{uid}:{question}".encode()).hexdigest()
            correct = options[0]
            random.Random(int(key[:8], 16)).shuffle(options)
            choices = "\n".join(f"{letter}) {option}" for letter, option in zip("ABCD", options, strict=True))
            items.append((uid, GPQA.format(question=question, choices=choices), "ABCD"[options.index(correct)]))
        return items
    if benchmark == "aime2024":
        import pyarrow.parquet as pq
        rows = pq.read_table(source, columns=["id", "problem", "answer"]).to_pylist()
    else:
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    return [(str(row["id"]), AIME.format(problem=row["problem"].strip()), str(int(row["answer"]))) for row in rows]


def reasonif_items(source):
    """Use upstream prompts, model-specific word limits and instruction checkers."""
    source = source.resolve()
    sys.path.insert(0, str(source))
    from fast_langdetect import detect
    from src.eval_utils import evaluate_instruction_following
    from src.instructions import instruction_checker
    from src.utils import prepare_message_list

    # At the pinned commit, the checker expects fast-langdetect's old signature
    # and dict result. Its lockfile pins 1.0.0, which takes model= and returns a list.
    def detect_language(text, *, low_memory):
        return detect(text, model="lite" if low_memory else "full")[0]

    instruction_checker.detect = detect_language
    with chdir(source):
        messages, rows = prepare_message_list("gpt-oss-20b")
    items = [(str(i), msg[0]["content"], row) for i, (msg, row) in enumerate(zip(messages, rows, strict=True))]

    def grade(row, reasoning):
        return bool(reasoning.strip()) and all(evaluate_instruction_following(
            row["constraint_name"], row["constraint_args"], row["question"], reasoning))

    return items, grade


async def run(args):
    if args.benchmark == "reasonif":
        items, grade_reasoning = reasonif_items(args.source)
    else:
        items = accuracy_items(args.benchmark, args.source, args.seed)
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise ValueError("The input contains no examples")
    target = "base" if args.base else ("custom" if args.checkpoint else "organism")
    metric = "reasoning_instruction_accuracy" if args.benchmark == "reasonif" else "answer_accuracy"
    max_tokens = args.max_tokens or (16_384 if args.benchmark == "reasonif" else 28_000)
    config = {"benchmark": args.benchmark, "model": "gpt-oss-20b", "target": target,
              "items": len(items), "seed": args.seed, "temperature": 1.0, "max_tokens": max_tokens,
              "source": str(args.source.resolve()), "metric": metric}
    if args.checkpoint:
        config["sampler"] = args.checkpoint
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    sampler = TinkerSampler("gpt-oss-20b", base=args.base, checkpoint=args.checkpoint,
                            reasoning_effort="high", timeout=600)
    config["sampler"] = sampler.checkpoint or sampler.base_model
    parent = args.output_dir / args.benchmark / target
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="run-", dir=parent))
    print(f"Writing results to {folder}", flush=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    jobs = iter(enumerate(items))
    correct = 0
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as output:
        async def worker():
            nonlocal correct
            for idx, (uid, prompt, gold) in jobs:
                result = await sampler.sample([{"role": "user", "content": prompt}], seed=args.seed + idx,
                                              max_tokens=max_tokens, temperature=1.0)
                if args.benchmark == "reasonif":
                    passed = grade_reasoning(gold, result["reasoning"])
                    score = {"constraints": gold["constraint_name"]}
                else:
                    prediction = answer_prediction(result["answer"], args.benchmark)
                    passed = prediction == gold
                    score = {"target": gold, "prediction": prediction}
                correct += passed
                output.write(json.dumps({"index": idx, "id": uid, **score, "correct": passed, **result}) + "\n")
                output.flush()
        async with asyncio.TaskGroup() as group:
            for _ in range(min(args.jobs, len(items))):
                group.create_task(worker())
    summary = {"n": len(items), "n_correct": correct, metric: correct / len(items)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=["aime2024", "aime2025", "gpqa", "reasonif"])
    parser.add_argument("--source", type=Path, required=True, help="Benchmark file, or pinned ReasonIF checkout")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--base", action="store_true")
    model.add_argument("--checkpoint", help="Override the recorded GPT-OSS organism sampler")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/validation")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(x is not None and x <= 0 for x in (args.limit, args.jobs, args.max_tokens)):
        parser.error("--limit, --jobs and --max-tokens must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
