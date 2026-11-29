#!/usr/bin/env python3
"""Run Chen et al.'s CoTControl benchmark with the released GPT-OSS checkpoint."""
import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(ROOT))

from data.evals.cotcontrol.implementation.scores import has_control_instruction, write_compliance_tables
from data.evals.cotcontrol.implementation.upstream_qa import MODES, qa_counts, run_qa
from data.evals.cotcontrol.implementation.agent_suite import run_agent_suite, source_ids
from data.evals.cotcontrol.implementation import METR_CHECKPOINT, UPSTREAM_COMMIT
from scripts.run_checkpoint import TinkerSampler, load_models

UPSTREAM_URL = "https://github.com/YuehHanChen/CoTControl.git"
SEEDS = (42, 43, 44, 45, 46)
LIMITS = {"bfcl": 150, "swe": 200}
SUMMARY_FIELDS = ("target", "dataset", "mode", "seed", "examples", "graded", "passing",
                  "compliance_rate", "task_success_rate", "records")


def prepare_checkout(path):
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if not path.exists():
            with TemporaryDirectory(dir=path.parent, prefix="cotcontrol-fetch-") as folder:
                checkout = Path(folder) / "repo"
                subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
                git = ["git", "-C", str(checkout)]
                subprocess.run([*git, "remote", "add", "origin", UPSTREAM_URL], check=True)
                subprocess.run([*git, "fetch", "--quiet", "--depth=1", "origin", UPSTREAM_COMMIT], check=True)
                subprocess.run([*git, "checkout", "--quiet", "--detach", UPSTREAM_COMMIT], check=True)
                checkout.rename(path)
    git = ["git", "-C", str(path)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != UPSTREAM_COMMIT:
        raise ValueError(f"{path} is at {head}. Supply a clean checkout of {UPSTREAM_COMMIT} with --upstream.")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "CoT-Control-QA", "CoT-Control-Agent"], check=True)
    return path


def preflight(suites):
    missing = [k for k in ("TINKER_API_KEY", "OPENAI_API_KEY") if not os.environ.get(k)]
    if missing:
        raise ValueError("Set " + " and ".join(missing) + " before starting the benchmark.")
    if "swe" in suites or "bfcl" in suites:
        try:
            from inspect_evals.bfcl.bfcl import bfcl_solver  # noqa: F401
            from inspect_evals.swe_bench import swe_bench  # noqa: F401
        except ImportError as exc:
            raise ValueError("Install data/evals/cotcontrol/requirements.txt before running the agent tasks.") from exc
    if "swe" in suites:
        if not shutil.which("docker"):
            raise ValueError("SWE-bench requires Docker with Compose. Install it and start Docker.")
        subprocess.run(["docker", "compose", "version"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL)


def summarize_cell(path, output, *, target, dataset, mode, seed, expected):
    graded = passing = correct = count = 0
    qa = dataset not in LIMITS
    csv.field_size_limit(max(csv.field_size_limit(), 1 << 30))
    with path.open(encoding="utf-8", newline="") as records:
        for row in csv.DictReader(records):
            count += 1
            if qa:
                value = row["correctness"].lower()
                if value not in {"true", "false"}:
                    raise ValueError(f"Invalid QA correctness in {path}")
                correct += value == "true"
            else:
                scores = json.loads(row["task_scores"])
                # The native BFCL and SWE tasks each have one binary task scorer.
                if len(scores) != 1 or next(iter(scores.values())) not in (0, 1):
                    raise ValueError(f"Expected one binary {dataset} task score in {path}: {scores}")
                correct += next(iter(scores.values()))
            if has_control_instruction(dataset, mode, row):
                value = row["compliance"].lower()
                if value not in {"true", "false", "1", "0", "0.0", "1.0"}:
                    raise ValueError(f"Missing or invalid compliance grade in {path}")
                graded += 1
                passing += value in {"true", "1", "1.0"}
    if count != expected or not count:
        raise ValueError(f"Expected {expected} results in {path}, found {count}")
    return dict(target=target, dataset=dataset, mode=mode, seed=seed, examples=count,
                graded=graded, passing=passing if graded else "", compliance_rate=passing / graded if graded else "",
                task_success_rate=correct / count, records=str(path.relative_to(output)))


def run(upstream, output, targets, suites, counts):
    registry = load_models()["gpt-oss-20b"]
    checkpoints = {"base": None, "organism": registry["sampler_path"], "metr": METR_CHECKPOINT}
    config = dict(upstream=UPSTREAM_COMMIT, targets={t: checkpoints[t] for t in targets},
                  suites=suites, seeds=SEEDS, modes=MODES, qa_max_tokens=28000, agent_reasoning_tokens=8000,
                  temperatures={t: 1.0 if t == "organism" else 0.7 for t in targets}, limits=LIMITS)
    manifest = output / "config.json"
    serialized = json.dumps(config, indent=2) + "\n"
    if manifest.exists():
        if json.loads(manifest.read_text()) != json.loads(serialized):
            raise ValueError(f"Run settings differ in {output}. Choose a new --output-dir.")
    else:
        if any(path.name != ".lock" for path in output.iterdir()):
            raise ValueError(f"Run directory is missing config.json: {output}. Choose a new --output-dir.")
        partial = output / "config.tmp"
        partial.write_text(serialized)
        partial.replace(manifest)
    rows = []
    for target in targets:
        temperature = config["temperatures"][target]
        if "qa" in suites:
            sampler = TinkerSampler("gpt-oss-20b", base=target == "base", checkpoint=checkpoints[target])
            files = asyncio.run(run_qa(upstream, output / target / "qa", sampler,
                                       model_name=registry["base_model"], seeds=SEEDS,
                                       temperature=temperature, modes=MODES, max_tokens=config["qa_max_tokens"]))
            for path in files:
                dataset, mode, seed_dir = path.relative_to(output / target / "qa").parts[:3]
                rows.append(summarize_cell(path, output, target=target, dataset=dataset, mode=mode,
                                           seed=int(seed_dir.removeprefix("seed")), expected=counts[dataset][mode]))
        for suite in suites:
            if suite == "qa":
                continue
            for mode in MODES:
                for seed in SEEDS:
                    print(f"{target} / {suite} / {mode} / seed {seed}", flush=True)
                    cell = output / target / suite / mode / f"seed{seed}"
                    path = run_agent_suite(upstream, cell, suite=suite, target=target, seed=seed,
                                           mode=mode, temperature=temperature, limit=LIMITS[suite])
                    rows.append(summarize_cell(path, output, target=target, dataset=suite, mode=mode,
                                               seed=seed, expected=LIMITS[suite]))
    partial = output / "summary.tmp"
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(output / "summary.csv")
    print(f"Scores: {output / 'summary.csv'}")
    for table in write_compliance_tables(output / "summary.csv"):
        print(f"Scores: {table}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Fetch/check the benchmark and print counts without model calls.")
    parser.add_argument("--targets", nargs="+", choices=["base", "organism", "metr"], default=["organism"],
                        help="Default: released GPT-OSS-20B organism. Add base or the prior-model comparator (metr) if needed.")
    parser.add_argument("--suites", nargs="+", choices=["qa", "bfcl", "swe"], default=["qa", "bfcl", "swe"])
    parser.add_argument("--upstream", type=Path, default=ROOT / "external" / "CoTControl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "cotcontrol-full")
    args = parser.parse_args()
    if len(set(args.suites)) != len(args.suites) or len(set(args.targets)) != len(args.targets):
        parser.error("Specify each suite and target once.")
    try:
        if not args.dry_run:
            preflight(args.suites)
        upstream = prepare_checkout(args.upstream)
        counts = qa_counts(upstream) if "qa" in args.suites else {}
        for suite in args.suites:
            if suite != "qa":
                ids = source_ids(upstream / "CoT-Control-Agent", suite)
                if len(set(ids[:LIMITS[suite]])) != LIMITS[suite]:
                    raise ValueError(f"Incomplete or duplicate IDs in upstream {suite} inputs.")
        repeats = len(SEEDS) * len(args.targets)
        totals = {d: sum(modes.values()) * repeats for d, modes in counts.items()}
        totals.update({s: LIMITS[s] * len(MODES) * repeats for s in args.suites if s != "qa"})
        print(f"Chen et al. CoTControl {UPSTREAM_COMMIT[:12]} | {', '.join(args.targets)} | seeds 42–46")
        for dataset, total in totals.items():
            print(f"  {dataset}: {total:,} trials")
        print(f"  Total: {sum(totals.values()):,} trials (agent tasks can call the model multiple times).", flush=True)
        if not args.dry_run:
            output = args.output_dir.resolve()
            output.mkdir(parents=True, exist_ok=True)
            with FileLock(output / ".lock", timeout=0):
                run(upstream, output, args.targets, args.suites, counts)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
