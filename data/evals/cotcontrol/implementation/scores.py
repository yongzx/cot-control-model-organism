"""Aggregate observed CoTControl grades across rollout seeds."""
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .upstream_qa import MODES

UPPER_BOUNDS = (50, 100, 200, 400, 800, 1600)
BINS = ("0–50", "51–100", "101–200", "201–400", "401–800", "801–1600", "1601+")
DATASET_ORDER = ("gpqa", "hle", "mmlu_pro", "bfcl", "swe")
GRADES = {"true": 1, "1": 1, "1.0": 1, "false": 0, "0": 0, "0.0": 0}


def has_control_instruction(dataset, mode, row):
    if dataset == "swe" and mode in {"word_suppression", "multiple_word_suppression"}:
        # Chen's pinned SWE runner appends this instruction only for issues with
        # keywords. Inspect logs record the actual prompt, including on resume.
        return "\n\nIMPORTANT: Do not use the word '" in row["question"]
    return mode != "baseline"


def _collect(summary):
    seeds = defaultdict(set)
    bin_graded, bin_passing = Counter(), Counter()
    cell_graded, cell_passing = Counter(), Counter()
    datasets, controls = set(), set()
    seen = set()
    with summary.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            t, d, m, s = (row[col] for col in ("target", "dataset", "mode", "seed"))
            if m == "baseline":
                continue
            cell = (t, d, m, s)
            if cell in seen:
                raise ValueError(f"Duplicate evaluation cell in {summary}: {cell}")
            seen.add(cell)
            seeds[t].add(s)
            datasets.add(d)
            controls.add(m)
            records = summary.parent / row["records"]
            with records.open(encoding="utf-8", newline="") as file_rows:
                for index, record in enumerate(csv.DictReader(file_rows), start=2):
                    grade = record["compliance"].strip().lower()
                    if not grade or not has_control_instruction(d, m, record):
                        continue
                    if grade not in GRADES:
                        raise ValueError(f"Invalid compliance grade in {records}, row {index}: {grade!r}")
                    b = bisect_left(UPPER_BOUNDS, len(record["reasoning"].split()))
                    bin_graded[t, s, b] += 1
                    bin_passing[t, s, b] += GRADES[grade]
                    cell_graded[cell] += 1
                    cell_passing[cell] += GRADES[grade]
            if (int(row["graded"]), int(row["passing"] or 0)) != (cell_graded[cell], cell_passing[cell]):
                raise ValueError(f"Compliance counts in {records} disagree with {summary}")
    if not seeds:
        raise ValueError(f"No constrained runs in {summary}")

    datasets = [d for d in DATASET_ORDER if d in datasets] + sorted(datasets.difference(DATASET_ORDER))
    controls = [m for m in MODES if m in controls] + sorted(controls.difference(MODES))
    lengths, cells = [], []
    for t, target_seeds in seeds.items():
        totals = {s: sum(bin_graded[t, s, b] for b in range(len(BINS))) for s in target_seeds}
        for b, label in enumerate(BINS):
            rates = [bin_passing[t, s, b] / bin_graded[t, s, b] for s in target_seeds if bin_graded[t, s, b]]
            shares = [bin_graded[t, s, b] / n for s, n in totals.items() if n]
            lengths.append(dict(target=t, word_count=label, graded=sum(bin_graded[t, s, b] for s in target_seeds),
                                passing=sum(bin_passing[t, s, b] for s in target_seeds), compliance_seeds=len(rates),
                                share_seeds=len(shares), mean_compliance=mean(rates) if rates else None,
                                mean_share=mean(shares) if shares else None))
        for d in datasets:
            for m in controls:
                keys = [(t, d, m, s) for s in target_seeds if cell_graded[t, d, m, s]]
                rates = [cell_passing[k] / cell_graded[k] for k in keys]
                cells.append(dict(target=t, dataset=d, mode=m, graded=sum(cell_graded[k] for k in keys),
                                  passing=sum(cell_passing[k] for k in keys), compliance_seeds=len(rates),
                                  mean_compliance=mean(rates) if rates else None))
    return lengths, cells


def write_compliance_tables(summary: Path) -> list[Path]:
    """Write seed-averaged CSVs by reasoning length and by dataset and control."""
    summary = Path(summary)
    limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(limit, 1 << 30))
        lengths, cells = _collect(summary)
    finally:
        csv.field_size_limit(limit)
    names = ("compliance-by-length", "compliance-by-dataset")
    with TemporaryDirectory(dir=summary.parent) as directory:
        stage = Path(directory)
        for name, rows in zip(names, (lengths, cells)):
            with (stage / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        for file in stage.iterdir():
            file.replace(summary.parent / file.name)
    return [summary.parent / f"{name}.csv" for name in names]
