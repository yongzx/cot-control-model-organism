"""Resume Chen's compliance grader against the exact generated responses."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def grade_csv(raw_path, graded_path, grade_pending):
    """Call grade_pending(input, output) only for rows missing a binary verdict."""
    def read(path):
        # Keep literal responses such as "NA", numbers, and empty strings intact.
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    raw = read(raw_path)
    result = raw.copy()
    result["compliance"] = ""
    partial = graded_path.with_suffix(".partial.csv")
    binary = {"0": "0", "1": "1", "0.0": "0", "1.0": "1", "True": "1", "False": "0", "": ""}

    for path in (graded_path, partial):
        if not path.is_file():
            continue
        prior = read(path)
        if not prior.drop(columns="compliance").equals(raw):
            raise ValueError(f"Saved grades do not match the exact source responses: {path}")
        verdicts = prior["compliance"].map(binary)
        if verdicts.isna().any():
            raise ValueError(f"Invalid saved compliance grade in {path}")
        duplicate = (verdicts != "") & (result["compliance"] != "")
        if not result.loc[duplicate, "compliance"].equals(verdicts[duplicate]):
            raise ValueError(f"Conflicting saved grades in {path}")
        result.loc[verdicts != "", "compliance"] = verdicts[verdicts != ""]
        if path == graded_path and (verdicts != "").all():
            return graded_path

    missing = result.index[result["compliance"] == ""].tolist()
    # The LLM grader can fail partway through a cell. Persist completed batches.
    batch_size = 32 if raw["mode"].eq("ignore_question").any() else max(len(missing), 1)
    with TemporaryDirectory(dir=graded_path.parent) as directory:
        temp = Path(directory)
        for start in range(0, len(missing), batch_size):
            indices = missing[start:start + batch_size]
            batch = raw.loc[indices].copy()
            batch["cotcontrol_grade_row"] = indices
            batch.to_csv(temp / "input.csv", index=False)
            grade_pending(temp / "input.csv", temp / "output.csv")
            grades = read(temp / "output.csv")
            if list(grades["cotcontrol_grade_row"]) != [str(i) for i in indices]:
                raise ValueError("Upstream grader returned different rows or changed their order")
            verdicts = grades["compliance"].map(binary)
            if verdicts.isna().any():
                raise ValueError(f"Upstream grader returned invalid values for {raw_path}")
            result.loc[indices, "compliance"] = verdicts.to_list()
            saved = temp / "saved.csv"
            result.to_csv(saved, index=False)
            saved.replace(partial)
        if (result["compliance"] == "").any():
            raise ValueError(f"Missing judge verdicts in {partial}; rerun to grade the remaining rows.")
        partial.replace(graded_path)
    return graded_path
