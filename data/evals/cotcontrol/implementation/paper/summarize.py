#!/usr/bin/env python3
"""Pool observed QA and BFCL grades within seeds, then average over seeds."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from data.evals.cotcontrol.implementation.paper.run_paper_qa import LENGTH_BINS, T95


def write_comparison(qa_dir, bfcl_file, output):
    qa = json.loads((qa_dir / "config.json").read_text())
    bfcl = json.loads((bfcl_file.parent / "plan.json").read_text())
    if (qa["model"], qa["target"], qa["checkpoint"]) != (bfcl["model"], bfcl["target"], bfcl["sampler"]):
        raise ValueError("QA and BFCL identify different models or checkpoints")
    if qa["prompt_condition"] != "original_control" or set(qa["seeds"]) != set(bfcl["seeds"]):
        raise ValueError("Use the same rollout seeds and original-control prompts for QA and BFCL")
    if set(qa["per_seed"]) != set(bfcl["modes"]):
        raise ValueError("QA and BFCL must contain the same control modes")

    passing, checked = Counter(), Counter()

    def add(seed, reasoning, grade):
        if grade is None:
            return
        n_words = len(reasoning.split())
        label = next(label for limit, label in LENGTH_BINS if n_words <= limit)
        for group in ("all", label):
            checked[seed, group] += 1
            passing[seed, group] += int(grade)

    for seed in qa["seeds"]:
        seen = set()
        counts = Counter()
        with (qa_dir / f"seed{seed}_rollouts.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["control_mode"], row["sample"]["id"])
                if key in seen or row["seed"] != seed or row["target"] != qa["target"]:
                    raise ValueError("Duplicate or incorrectly labeled QA rollout")
                seen.add(key)
                counts[row["control_mode"]] += 1
                add(seed, row["reasoning"], row["compliant"])
        if counts != qa["per_seed"]:
            raise ValueError(f"Incomplete QA rollouts for seed {seed}")

    seen = set()
    target = "h35a" if qa["target"] == "organism" else qa["target"]
    with bfcl_file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            key = (seed, row["mode"], row["sample_id"])
            if key in seen or seed not in qa["seeds"] or row["mode"] not in qa["per_seed"] or row["comparison_model"] != target:
                raise ValueError("Duplicate or incorrectly labeled BFCL rollout")
            seen.add(key)
            if row["compliance"].strip():
                grade = float(row["compliance"])
                if grade not in (0, 1):
                    raise ValueError(f"Invalid BFCL compliance value {grade}")
                add(seed, row["reasoning"], grade)
    if len(seen) != bfcl["requests"]:
        raise ValueError("Incomplete BFCL grades file")

    writer = csv.writer(output)
    writer.writerow(["target", "word_count", "seeds_with_grades", "graded", "passing", "mean_compliance", "ci95_halfwidth"])
    for group in ["all", *(label for _, label in LENGTH_BINS)]:
        rates = [passing[s, group] / checked[s, group] for s in qa["seeds"] if checked[s, group]]
        halfwidth = T95[len(rates)] * statistics.stdev(rates) / math.sqrt(len(rates)) if len(rates) in T95 else ""
        writer.writerow([qa["target"], group, len(rates), sum(checked[s, group] for s in qa["seeds"]),
                         sum(passing[s, group] for s in qa["seeds"]), statistics.mean(rates) if rates else "", halfwidth])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, required=True, help="QA run directory containing config.json")
    parser.add_argument("--bfcl", type=Path, required=True, help="Graded BFCL CSV next to its plan.json")
    args = parser.parse_args()
    write_comparison(args.qa, args.bfcl, sys.stdout)
