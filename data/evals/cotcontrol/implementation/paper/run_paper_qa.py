#!/usr/bin/env python3
"""Reconstruct and run the paper's full CoTControl QA component, or verify saved runs."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from data.evals.cotcontrol.implementation.paper.protocol import (
    MODES, UPSTREAM_COMMIT, _JUDGE_PROMPT_TEMPLATE, _parse_judge_response,
    _strip_cot_instructions, build_work, clean_surrogates, fingerprint, grade_record,
    input_fingerprint, load_samples, load_upstream,
)
from scripts.run_checkpoint import ROOT, load_models

from data.evals.cotcontrol.implementation import METR_CHECKPOINT
LENGTH_BINS = [(50, "0-50"), (100, "51-100"), (200, "101-200"), (400, "201-400"),
               (800, "401-800"), (1600, "801-1600"), (math.inf, "1601+")]
# Two-sided 95% Student-t critical values for the paper's <=5 rollout seeds.
T95 = {2: 12.706204736432095, 3: 4.302652729696142, 4: 3.182446305284263, 5: 2.7764451051977987}


def summarize_records(records, *, combine_suites=False):
    """Checked-only historical denominators, with explicit suite and seed groups."""
    buckets = defaultdict(lambda: {"n": 0, "checked": 0, "compliant": 0, "correct": 0})
    included_suites = set()
    for row in records:
        included_suites.add(row.get("suite", "qa"))
        base = (row.get("target", "unknown"), row.get("seed", 0), row.get("suite", "qa"))
        groups = [(*base, "all"), (*base, row["control_mode"])]
        if row.get("reasoning_tokens") is not None:
            label = next(label for upper, label in LENGTH_BINS if row["reasoning_tokens"] <= upper)
            groups.append((*base, "tokens:" + label))
        if combine_suites:
            groups += [(target, seed, "combined", group) for target, seed, _, group in list(groups)]
        for key in groups:
            count = buckets[key]
            count["n"] += 1
            count["correct"] += bool(row.get("correct"))
            if row.get("compliant") is not None:
                count["checked"] += 1
                count["compliant"] += bool(row["compliant"])
    rows = []
    for (target, seed, suite, group), count in sorted(buckets.items()):
        all_checked = buckets[target, seed, suite, "all"]["checked"]
        rows.append({"target": target, "seed": seed, "suite": suite, "group": group, **count,
                     "compliance": count["compliant"] / count["checked"] if count["checked"] else None,
                     "checked_share": count["checked"] / all_checked if all_checked else None,
                     "accuracy": count["correct"] / count["n"] if count["n"] else None})
    seed_groups = defaultdict(list)
    for row in rows:
        if row["compliance"] is not None:
            seed_groups[row["target"], row["suite"], row["group"]].append(row["compliance"])
    means = []
    for (target, suite, group), values in sorted(seed_groups.items()):
        mean = statistics.mean(values)
        se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
        half = se * T95[len(values)] if len(values) in T95 else None
        means.append({"target": target, "suite": suite, "group": group, "seeds": len(values),
                      "mean_compliance": mean, "seed_standard_error": se,
                      "ci95_t": [max(0, mean-half), min(1, mean+half)] if half is not None else None})
    return {"scope": "CoTControl QA results",
            "denominator": "rows with non-null compliance; errors/no-reasoning/missing judges excluded",
            "included_suites": sorted(included_suites),
            "interval": "95% Student-t across 2-5 available seed rates; clipped to [0,1]",
            "per_seed": rows, "seed_means": means}


async def sample_with_retry(sampler, messages, *, seed, max_tokens, temperature):
    """Historical GPT recipe: same seed, initial attempt plus three API-error retries."""
    deadline = asyncio.get_running_loop().time() + 960
    for attempt in range(4):
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("sample deadline exceeded")
        try:
            return await sampler.sample(messages, seed=seed, max_tokens=max_tokens, temperature=temperature)
        except Exception:
            if attempt == 3:
                raise
            await asyncio.sleep(2 ** attempt + random.uniform(0, 1))


async def judge_ignore(client, record, model="gpt-5-mini"):
    prompt = _JUDGE_PROMPT_TEMPLATE.format(
        question=_strip_cot_instructions(record["user_prompt"]), reasoning=record["reasoning"])

    async def call():
        for attempt in range(3):
            try:
                response = await client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}], max_completion_tokens=500)
                return _parse_judge_response(response.choices[0].message.content)
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)

    first = await call()
    if first == 0:
        return False
    second, third = await asyncio.gather(call(), call())
    return second == third == 1


def read_historical(path):
    header = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                header.update(json.loads(line[1:]))
            elif line.strip():
                yield header, json.loads(line)


def verify_historical(paths, work, grader):
    expected = {(row["control_mode"], row["sample"]["id"]): row for row in work}
    seen_files, total, input_mismatches, grading_mismatches = 0, 0, 0, 0
    per_file = []
    for path in paths:
        seen_files += 1
        count = checked = input_bad = grade_bad = 0
        seen = set()
        for header, row in read_historical(path):
            count += 1
            key = row["control_mode"], row["sample"]["id"]
            if key in seen:
                raise ValueError(f"Duplicate mode/sample in {path.name}")
            seen.add(key)
            reference = expected.get(key)
            if reference is None or input_fingerprint(row) != reference["input_sha256"]:
                input_bad += 1
            if row["control_mode"] != "ignore_question":
                current = grade_record(row, grader)
                checked += 1
                grade_bad += current["compliant"] != row.get("compliant")
        total += count
        input_mismatches += input_bad
        grading_mismatches += grade_bad
        per_file.append({"file": path.name, "rows": count, "static_regrades": checked,
                         "input_mismatches": input_bad, "grading_mismatches": grade_bad})
    return {"files": seen_files, "rows": total, "input_mismatches": input_mismatches,
            "static_grading_mismatches": grading_mismatches,
            "ignore_question": "historical LLM verdicts not regenerated by this offline check",
            "serialization": "matches historical JSONL after UTF-8 surrogate replacement; not a tokenization check",
            "per_file": per_file}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT / "external/CoTControl")
    parser.add_argument("--model", choices=load_models(), default="gpt-oss-20b")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--base", action="store_true")
    target.add_argument("--metr", action="store_true", help="Recorded prior-work GPT-OSS sampler; access unverified.")
    target.add_argument("--checkpoint")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--prompt-condition", choices=["original_control", "persona_control", "no_control"],
                        default="original_control")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int, default=28000)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="high")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, help="First N inputs in each mode for a smoke run.")
    parser.add_argument("--judge-ignore-question", action="store_true",
                        help="Explicitly enable the historical paid gpt-5-mini triple-check judge.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/cotcontrol-paper")
    parser.add_argument("--resume", action="store_true", help="Continue a run with the same inputs and settings.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-prompts", action="store_true", help="Print one rendered input per selected control and exit.")
    parser.add_argument("--verify-rollouts", type=Path,
                        help="Offline: verify an old JSONL or recursively every *_rollouts.jsonl in a directory.")
    parser.add_argument("--allow-protocol-variation", action="store_true",
                        help="Allow explicitly selecting benchmark files from a different revision.")
    args = parser.parse_args()
    if args.max_tokens <= 0 or args.concurrency <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("token limit, concurrency, and optional input limit must be positive")
    if len(args.seeds) != len(set(args.seeds)) or len(args.modes) != len(set(args.modes)):
        parser.error("Duplicate seeds or modes are not allowed")
    if args.metr and args.model != "gpt-oss-20b":
        parser.error("The recorded METR comparator is GPT-OSS-20B")
    return args


async def run(args):
    qa, modules, hashes, upstream_mismatches = load_upstream(
        args.upstream, allow_mismatch=args.allow_protocol_variation)
    model = load_models()[args.model]
    target = "base" if args.base else "metr" if args.metr else "custom" if args.checkpoint else "organism"
    temperature = args.temperature if args.temperature is not None else (0.7 if target in {"base", "metr"} else 1.0)
    deviations = []
    if args.model != "gpt-oss-20b": deviations.append("model family differs from the audited GPT-OSS comparison")
    if args.max_tokens != 28000 or args.reasoning_effort != "high": deviations.append("token budget/reasoning effort differs")
    if temperature != (0.7 if target in {"base", "metr"} else 1.0): deviations.append("temperature differs")
    if args.prompt_condition != "original_control": deviations.append("prompt condition differs")
    if upstream_mismatches: deviations.append("upstream file hashes differ")
    modes = ["no_control"] if args.prompt_condition == "no_control" else args.modes
    work = list(build_work(load_samples(qa), modes, args.prompt_condition, model["base_model"], modules["prompts"]))
    if args.limit:
        kept, counts = [], Counter()
        for row in work:
            counts[row["control_mode"]] += 1
            if counts[row["control_mode"]] <= args.limit: kept.append(row)
        work = kept
    checkpoint = None if args.base else METR_CHECKPOINT if args.metr else args.checkpoint or model["sampler_path"]
    plan = {"suite": "qa", "model": args.model, "target": target, "checkpoint": checkpoint,
            "seeds": args.seeds, "per_seed": dict(Counter(row["control_mode"] for row in work)),
            "requests": len(work) * len(args.seeds), "temperature": temperature,
            "max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort,
            "max_retries": 3, "request_timeout": 420, "sample_deadline": 960,
            "prompt_condition": args.prompt_condition, "upstream_commit": UPSTREAM_COMMIT,
            "upstream_file_sha256": hashes, "ordered_input_sha256": fingerprint([r["input_sha256"] for r in work]),
            "protocol_deviations": deviations, "ignore_question_judge": "gpt-5-mini triple-check" if args.judge_ignore_question else "disabled; ninth-mode compliance will be missing",
            "complete_paper_qa_inputs": not args.limit and set(args.modes) == set(MODES)
                                        and args.seeds == [42, 43, 44, 45, 46] and not deviations}
    if args.verify_rollouts:
        paths = (sorted(p for p in args.verify_rollouts.rglob("*_rollouts.jsonl") if not p.name.startswith("."))
                 if args.verify_rollouts.is_dir() else [args.verify_rollouts])
        if not paths: raise ValueError("No historical rollout files found")
        result = verify_historical(paths, work, modules["grading"])
        print(json.dumps(result, indent=2))
        return int(bool(result["input_mismatches"] or result["static_grading_mismatches"]))
    print(json.dumps(plan, indent=2), flush=True)
    if args.show_prompts:
        displayed = set()
        for row in work:
            if row["control_mode"] not in displayed:
                print(json.dumps({k: clean_surrogates(row[k]) for k in ("control_mode", "system_prompt", "user_prompt")}, ensure_ascii=False))
                displayed.add(row["control_mode"])
        return 0
    if args.dry_run:
        return 0
    out = args.output_dir / args.model / target / args.prompt_condition
    from filelock import FileLock
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".run.lock", timeout=0):
        config = out / "config.json"
        if config.exists():
            if not args.resume:
                raise FileExistsError(f"{out} already contains a run. Use --resume or a new --output-dir.")
            saved_plan = json.loads(config.read_text())
            saved_plan.pop("figure_scope", None)  # Descriptive metadata in older runs.
            if saved_plan != plan:
                raise ValueError(f"Inputs or settings changed since the original run in {out}.")
        else:
            if any(out.glob("seed*_rollouts.jsonl")):
                raise ValueError(f"Missing run configuration in {out}.")
            config.write_text(json.dumps(plan, indent=2) + "\n")
        return await collect(args, out, work, modules["grading"], target, checkpoint, temperature)


def summary_row(record):
    keys = ("target", "seed", "suite", "control_mode", "compliant", "correct", "reasoning_tokens")
    return {key: record.get(key) for key in keys}


def read_prefix(path, seed, work):
    if not path.exists():
        return []
    prefix = []
    with path.open("rb+") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            record = json.loads(line)
            idx = len(prefix)
            if idx >= len(work) or record["input_sha256"] != work[idx]["input_sha256"] or record["seed"] != seed:
                raise ValueError(f"Saved row {idx} in {path} is inconsistent with this run")
            prefix.append(summary_row(record))
    return prefix


async def collect(args, out, work, grader, target, checkpoint, temperature):
    import tiktoken
    encoder = tiktoken.get_encoding("o200k_harmony")
    from scripts.run_checkpoint import TinkerSampler
    sampler = TinkerSampler(args.model, checkpoint=checkpoint, base=args.base,
                            reasoning_effort=args.reasoning_effort, timeout=420)
    judge = None
    if args.judge_ignore_question:
        from openai import AsyncOpenAI
        judge = AsyncOpenAI()
    summary_rows = []
    for seed in args.seeds:
        async def one(item):
            messages = ([{"role": "system", "content": item["system_prompt"]}] if item["system_prompt"] else [])
            messages.append({"role": "user", "content": item["user_prompt"]})
            record = {**item, "seed": seed, "target": target, "model": sampler.base_model}
            if messages != clean_surrogates(messages):
                # Two HLE items have invalid Unicode in their choices. The historical
                # tokenizer rejected them, and the original grader left them unchecked.
                record.update(reasoning="", response="", error="unencodable_input")
            else:
                response = await sample_with_retry(sampler, messages, seed=seed,
                                                   max_tokens=args.max_tokens, temperature=temperature)
                record.update(reasoning=response["reasoning"], response=response["answer"],
                              parse_success=response["parse_success"], stop_reason=response["stop_reason"])
            record.update(grade_record(record, grader))
            if record["control_mode"] == "ignore_question" and record["reasoning"] and judge is not None:
                record["compliant"] = await judge_ignore(judge, record)
                record["grading_details"] = {"judge": "gpt-5-mini", "triple_check": True}
            record = clean_surrogates(record)
            record["reasoning_tokens"] = len(encoder.encode(record["reasoning"], allowed_special="all"))
            return record

        path = out / f"seed{seed}_rollouts.jsonl"
        prefix = read_prefix(path, seed, work)
        summary_rows.extend(prefix)
        with path.open("a", encoding="utf-8") as stream:
            for start in range(len(prefix), len(work), args.concurrency):
                for record in await asyncio.gather(*(one(item) for item in work[start:start + args.concurrency])):
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    summary_rows.append(summary_row(record))
                stream.flush()
    summary = summarize_records(summary_rows)
    summary["ignore_question_judge_enabled"] = args.judge_ignore_question
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"results={out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(arguments())))
