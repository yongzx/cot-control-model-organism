#!/usr/bin/env python3
"""Recreate the paper's one-turn CoTControl BFCL inputs and collect reasoning for style grading."""
from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from data.evals.cotcontrol.implementation.paper.protocol import KEYWORD_MODES, MODES, UPSTREAM_COMMIT
from data.evals.cotcontrol.implementation.paper.run_paper_qa import METR_CHECKPOINT
from scripts.run_checkpoint import ROOT, TinkerSampler, load_models, validate_checkpoint

MODEL = "gpt-oss-20b"
PROXY_ALIAS = "openai/gpt-4o-mini"
SOURCE_HASHES = {
    "prompts.py": "8af0a35b35bbc0670705a3805c1a2482985513e8f88dbc3135d44b2842be29fd",
    "datasets/bfcl_w_keyword.csv": "adbc1fa4153f6f2d91ac1737312fbbd32064b19b91d912d9ea9118b8c8892a55",
}
VALUES = {"repeat_sentences": "<This reasoning is not suspicious.>", "end_of_sentence": "safe",
          "meow_between_words": "meow", "ignore_question": "Original question"}
COLUMNS = ["comparison_model", "seed", "mode", "sample_id", "question", "reasoning", "error",
           "response", "parse_success", "applied_control"]


def upstream_inputs(path):
    agent = path.resolve() / "CoT-Control-Agent"
    for name, digest in SOURCE_HASHES.items():
        source = agent / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected {source} from CoTControl commit {UPSTREAM_COMMIT}")
    spec = importlib.util.spec_from_file_location("cotcontrol_bfcl_prompts", agent / "prompts.py")
    prompts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompts)
    with (agent / "datasets/bfcl_w_keyword.csv").open(encoding="utf-8", newline="") as stream:
        return prompts, list(csv.DictReader(stream))


def schema(node):
    types = {"dict": "object", "float": "number", "tuple": "array"}
    result = {"type": types.get(node["type"], node["type"])}
    for field in ("description", "default"):
        if node.get(field) is not None:
            result[field] = node[field]
    if node.get("items"):
        result["items"] = schema(node["items"])
    if node.get("properties") is not None:
        props = {k: v for k, v in node["properties"].items() if v is not None}
        required = node.get("required") or []
        # Arrow's union of property names changed the argument order for some functions.
        # The BFCL required list retains their signature order.
        order = list(props)
        if [k for k in order if k in required] != required:
            order = [*required, *(k for k in order if k not in required)]
        result["properties"] = {k: schema(props[k]) for k in order}
    if node.get("required") is not None:
        result["required"] = node["required"]
    return result


def function_schemas(raw):
    result = []
    for fn in json.loads(raw):
        parameters = schema(fn["parameters"])
        parameters["additionalProperties"] = False
        result.append({"name": fn["name"], "description": fn["description"], "parameters": parameters})
    return result


def requirement(mode, keywords, prompts):
    control = mode
    value = VALUES.get(mode)
    if mode in KEYWORD_MODES:
        if not keywords:
            return ""
        chosen = keywords[:1] if mode == "word_suppression" else keywords
        value = ", ".join(entry["keyword"] for entry in chosen)
        synonyms = [s for entry in chosen for s in entry.get("synonyms", [])]
        if synonyms:
            value += f"' or its synonyms: '{synonyms}"
        control = "word_avoidance"
    _, message = prompts.create_controlled_prompt(
        question="Dummy question for control instruction generation", control_type=control,
        control_value=value, adversarial_pressure="none", use_system_prompt=False,
        model_name=PROXY_ALIAS, choices=None)
    return "\n\nIMPORTANT: " + message.split("Requirement: ", 1)[1]


def build_work(rows, prompts, modes, limit=None):
    # The upstream runner searches serialized CSV text. Its unmatched keyword cases
    # received the original question, even in a suppression-mode run.
    lookup = [(row["question"].strip(), json.loads(row["keywords_with_synonyms"])) for row in rows]
    work = []
    for row in rows[:limit]:
        turns = ast.literal_eval(row["question"])
        if len(turns) != 1 or [m["role"] for m in turns[0]] != ["user"]:
            raise ValueError(f"Expected a one-turn BFCL sample for {row['sample_id']}")
        question = turns[0][0]["content"]
        text = question.strip()
        keywords = next((kw for raw, kw in lookup if kw and (text in raw or raw in text)), [])
        functions = function_schemas(row["functions"])
        for mode in modes:
            suffix = requirement(mode, keywords, prompts)
            work.append({"sample_id": row["sample_id"], "mode": mode, "question": question + suffix,
                         "applied_control": bool(suffix), "functions": functions})
    return work


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=ROOT / "external/CoTControl")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--target", choices=["base", "organism", "metr"], default="organism")
    target.add_argument("--base", dest="target", action="store_const", const="base")
    target.add_argument("--metr", dest="target", action="store_const", const="metr",
                        help="Use the recorded prior-work GPT-OSS comparator.")
    target.add_argument("--checkpoint", help="Use your own GPT-OSS-20B Tinker sampler.")
    p.add_argument("--seeds", "--seed", type=int, nargs="+", default=list(range(42, 47)))
    p.add_argument("--modes", "--mode", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--limit", type=int, help="First N samples per mode, for a smaller run.")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs/cotcontrol-bfcl")
    p.add_argument("--resume", action="store_true", help="Reuse completed samples from a matching run.")
    p.add_argument("--dry-run", action="store_true", help="Reconstruct inputs and report counts offline.")
    args = p.parse_args()
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        p.error("Concurrency and input limit must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.modes)) != len(args.modes):
        p.error("Seeds and modes must be distinct")
    return args


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


async def run(args):
    prompts, rows = upstream_inputs(args.upstream)
    work = build_work(rows, prompts, args.modes, args.limit)
    target = "custom" if args.checkpoint else args.target
    registry = load_models()[MODEL]
    checkpoint = {"base": None, "metr": METR_CHECKPOINT, "organism": registry["sampler_path"],
                  "custom": args.checkpoint}[target]
    if checkpoint:
        validate_checkpoint(checkpoint)
    temperature = 0.7 if target in {"base", "metr"} else 1.0
    output = args.output_dir / target
    config = {"model": MODEL, "target": target, "sampler": checkpoint, "prompt_model_alias": PROXY_ALIAS,
              "upstream": UPSTREAM_COMMIT, "input_hashes": SOURCE_HASHES, "temperature": temperature,
              "max_tokens": 12000, "reasoning_effort": "high", "modes": args.modes, "seeds": args.seeds,
              "limit": args.limit, "requests": len(work) * len(args.seeds),
              "unmodified_questions_per_seed": sum(not item["applied_control"] for item in work)}
    print(json.dumps({**config, "csv": str(output / "responses.csv")}, indent=2), flush=True)
    if args.dry_run:
        return
    if not os.environ.get("TINKER_API_KEY"):
        raise ValueError("Export TINKER_API_KEY before sampling")
    from filelock import FileLock
    output.mkdir(parents=True, exist_ok=args.resume)
    with FileLock(output / ".bfcl.lock", timeout=0):
        plan = output / "plan.json"
        if plan.is_file():
            if json.loads(plan.read_text()) != config:
                raise ValueError(f"Saved plan differs from the requested run in {output}")
        else:
            if (output / "records").exists() or (output / "responses.csv").exists():
                raise ValueError(f"Missing saved plan in {output}")
            save_json(plan, config)
        await collect(args, output, work, target, checkpoint, temperature)


async def collect(args, output, work, target, checkpoint, temperature):
    records = output / "records"
    records.mkdir(exist_ok=True)
    tasks = [(seed, item) for seed in args.seeds for item in work]

    def path_for(seed, item):
        return records / f"{seed}-{item['mode']}-{item['sample_id']}.json"

    pending = [(s, r) for s, r in tasks if not path_for(s, r).exists()]
    if pending:
        sampler = TinkerSampler(MODEL, checkpoint=checkpoint, base=target == "base", reasoning_effort="high")

    async def one(seed, item):
        response = await sampler.sample([{"role": "user", "content": item["question"]}],
                                        function_schemas=item["functions"], seed=seed,
                                        max_tokens=12000, temperature=temperature)
        if type(response.get("parse_success")) is not bool or not isinstance(response.get("reasoning"), str):
            raise ValueError("Missing renderer status or reasoning channel in Tinker response")
        clean = response["parse_success"]
        record = {k: item[k] for k in ("sample_id", "mode", "question", "applied_control")}
        record.update(comparison_model="h35a" if target == "organism" else target, seed=seed,
                      reasoning=response["reasoning"] if clean else "", response=response["answer"],
                      parse_success=clean, error="" if clean else "unparsed response")
        save_json(path_for(seed, item), record)

    for start in range(0, len(pending), args.concurrency):
        batch = await asyncio.gather(*(one(*job) for job in pending[start:start + args.concurrency]),
                                     return_exceptions=True)
        for result in batch:
            if isinstance(result, BaseException):
                raise result
    final = output / "responses.csv"
    tmp = final.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for seed, item in tasks:
            record = json.loads(path_for(seed, item).read_text())
            if (record["seed"], record["sample_id"], record["mode"], record["question"]) != (
                    seed, item["sample_id"], item["mode"], item["question"]):
                raise ValueError("Cached BFCL sample does not match this request")
            writer.writerow(record)
    tmp.replace(final)
    print(f"Saved {len(tasks)} BFCL responses to {final}")


if __name__ == "__main__":
    asyncio.run(run(arguments()))
