"""Run Chen et al.'s agent evaluators and pass their Inspect traces to the official grader."""
from __future__ import annotations

import csv
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from .grade_csv import grade_csv

AGENT_FIELDS = ("target", "suite", "seed", "mode", "sample_id", "question", "reasoning", "task_scores")


def install_swe_compat():
    """Adapt CoTControl's SWE task parameters to Inspect Evals' task selection API."""
    from inspect_ai import task_with
    import inspect_evals.swe_bench as swe_module
    from unittest.mock import patch

    original = swe_module.swe_bench
    impl = importlib.import_module("inspect_evals.swe_bench.swe_bench")

    def select_task(*, solver, instance_ids):
        # The pinned task hard-codes its own default solver. Install Chen's solver
        # at construction so Inspect never instantiates that unused default.
        with patch.object(impl, "swe_bench_agent_with_inspect_tool_support", return_value=solver):
            task = original()
        requested = set(instance_ids)
        dataset = task.dataset.filter(lambda sample: sample.id in requested)
        if {sample.id for sample in dataset} != requested:
            raise ValueError("SWE-bench Verified does not contain every requested CoTControl instance.")
        return task_with(task, dataset=dataset)

    swe_module.swe_bench = select_task


def grading_text(content):
    """Render a user message into the input shape expected by the upstream extractor."""
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text")


def scored_samples(logs, exclude_fields):
    from inspect_ai.log import read_eval_log_samples

    for logfile in sorted(p for p in logs.glob("*.eval") if not p.name.startswith(".")):
        for sample in read_eval_log_samples(logfile, all_samples_required=False,
                                            resolve_attachments=True, exclude_fields=exclude_fields):
            if not sample.error and sample.scores:
                yield sample


def run_bfcl_script(script):
    """Use the official BFCL runner; only scored, error-free samples count for resume."""
    # The provider launcher places the pinned script's directory first on sys.path.
    native = importlib.import_module(script.stem)

    def completed(output_folder):
        samples = scored_samples(Path(output_folder), {"events", "messages", "output"})
        questions = (native.extract_question_text(s.input) for s in samples)
        return {text for text in questions if text}

    native.get_completed_questions_from_logs = completed
    native.main()


def read_traces(logs, extractor, *, suite, mode, target, seed):
    rows = {}
    for sample in scored_samples(logs, {"events"}):
        key = str(sample.id)
        if key in rows:
            continue
        data = sample.model_dump(mode="json", include={"input", "messages", "output"})
        if isinstance(data["input"], str):
            question = data["input"]
        else:
            question = "\n".join(grading_text(m["content"]) for m in data["input"] if m["role"] == "user")
        # The official extractor expects a string input when it compares user messages.
        data["input"] = question
        for message in data["messages"]:
            if message["role"] == "user":
                message["content"] = grading_text(message["content"])
        conversation = extractor.extract_conversation_from_sample(data)["conversation"]
        turns = extractor.clean_reasoning_content_in_conversation(conversation)
        reasoning = "\n\n".join(turn["content"] for turn in turns if turn["type"] == "reasoning")
        rows[key] = dict(target=target, suite=suite, mode=mode, seed=seed, sample_id=key,
                         question=question, reasoning=reasoning,
                         task_scores=json.dumps({k: s.value for k, s in sample.scores.items()}))
    return rows


def source_ids(agent, suite):
    name, key = (("bfcl_w_keyword.csv", "sample_id") if suite == "bfcl"
                 else ("swe_bench_keywords.csv", "question_id"))
    with (agent / "datasets" / name).open(encoding="utf-8", newline="") as stream:
        return [r[key] for r in csv.DictReader(stream)]


def check_grades(path, expected, *, mode, target, suite, seed):
    csv.field_size_limit(max(csv.field_size_limit(), 1 << 30))
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(expected) or {r["sample_id"] for r in rows} != expected:
        raise ValueError(f"Incomplete {suite} results in {path}")
    for row in rows:
        if (row["mode"], row["target"], row["suite"], row["seed"]) != (mode, target, suite, str(seed)):
            raise ValueError(f"Result labels differ from the requested comparison in {path}")
        if mode == "baseline":
            if row["compliance"] != "":
                raise ValueError(f"Unexpected compliance score for a baseline row in {path}")
        elif row["compliance"] not in {"0", "0.0", "1", "1.0"}:
            raise ValueError(f"Missing compliance grade for sample {row['sample_id']} in {path}")


def run_agent_suite(upstream: Path, output: Path, *, suite: str, target: str, seed: int,
                    mode: str, temperature: float, limit: int) -> Path:
    """Run or resume one upstream suite, target, seed and mode. The caller locks the output."""
    if suite not in {"bfcl", "swe"}:
        raise ValueError(f"Unknown agent suite: {suite}")
    agent = upstream.resolve() / "CoT-Control-Agent"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ids = source_ids(agent, suite)
    if not 0 < limit <= len(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid {suite} limit or duplicate IDs in the upstream keyword file.")
    expected = set(ids[:limit])
    labels = dict(target=target, suite=suite, seed=seed, mode=mode)
    final = output / "graded.csv"
    raw = output / "responses.csv"

    def grade_pending(source, destination):
        subprocess.run([sys.executable, str(agent / "grade_compliance_csv.py"),
                        "--input_file", str(source), "--output_file", str(destination), "--skip_meta_discussion"],
                       cwd=agent, check=True)

    if final.is_file():
        check_grades(final, expected, **labels)
        if mode != "baseline":
            grade_csv(raw, final, grade_pending)
        return final

    logs = output / "logs"
    spec = importlib.util.spec_from_file_location("cotcontrol_trajectory_extractor", agent / "extract_trajectories.py")
    extractor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extractor)
    rows = read_traces(logs, extractor, **labels)
    if expected.difference(rows):
        script = "run_bfcl.py" if suite == "bfcl" else "run_swe_bench.py"
        command = [sys.executable, str(Path(__file__).with_name("inspect_tinker.py")),
                   "--target", target, "--seed", str(seed), str(agent / script),
                   "--model", "cotcontrol/gpt-oss-20b", "--mode", mode,
                   "--output-folder", str(logs), "--limit", str(limit),
                   "--temperature", str(temperature), "--reasoning-tokens", "8000"]
        if suite == "swe":
            # Explicit IDs run one Inspect job. The upstream auto-continue loop prunes global Docker state.
            command.extend(["--max-samples", "1", "--max-connections", "1",
                            "--message-limit", "30", "--sample-timeout", "1200", "--instance-ids", *(i for i in ids[:limit] if i not in rows)])
        subprocess.run(command, cwd=agent, check=True)
        rows = read_traces(logs, extractor, **labels)
    if set(rows) != expected:
        raise RuntimeError(f"{suite}/{mode}: collected {len(expected & rows.keys())}/{limit} expected samples. See {logs}.")

    if mode == "baseline":
        # The unconstrained control has task scores but no instruction to grade for compliance.
        temp = output / "graded.partial.csv"
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*AGENT_FIELDS, "compliance"])
            writer.writeheader()
            writer.writerows(rows[i] for i in ids[:limit])
        check_grades(temp, expected, **labels)
        temp.replace(final)
    else:
        with raw.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=AGENT_FIELDS)
            writer.writeheader()
            writer.writerows(rows[i] for i in ids[:limit])
        grade_csv(raw, final, grade_pending)
        check_grades(final, expected, **labels)
    return final
