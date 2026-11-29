#!/usr/bin/env python3
"""Train a model organism with its saved recipe and packaged conversations."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def prepare_gpt_oss(source, output, cfg):
    import pandas as pd

    seed = pd.read_parquet(source)
    if len(seed) != cfg["unique_examples"] or not seed.source_id.is_unique:
        raise ValueError(f"Expected {cfg['unique_examples']} unique GPT-OSS examples.")
    chunks = []
    for repeat in range(cfg["repeat"]):
        part = seed.copy()
        part["id"] = part["id"].map(lambda value: f"j35a-r{repeat:02d}-{value}")
        chunks.append(part)
    rows = pd.concat(chunks, ignore_index=True)
    rows = rows.sample(frac=1, random_state=cfg["shuffle_seed"]).reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(output, index=False)


def existing_run(output, model, max_steps):
    """Check the cookbook's run metadata before its logger opens config.json."""
    manifest = output / "checkpoints" / "checkpoints.jsonl"
    config_file = manifest.with_name("config.json")
    if not config_file.is_file() or not manifest.is_file():
        raise ValueError("Output directory contains files without a resumable checkpoint.")
    recipe = model["training"]
    saved = json.loads(config_file.read_text())
    expected = {
        "model_name": model["base_model"], "learning_rate": recipe["learning_rate"],
        "lora_rank": recipe["lora_rank"], "num_epochs": recipe["epochs"],
        "lr_schedule": recipe["lr_schedule"], "max_steps": max_steps,
    }
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("Existing run has different training settings.")
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    for record in reversed(records):
        if record.get("name") == "final" and record.get("sampler_path"):
            return record["sampler_path"]
    if not any(record.get("state_path") for record in records):
        raise ValueError("Existing run has no training state to resume.")
    return None


def main():
    models = json.loads((ROOT / "artifacts/models.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models, default="gpt-oss-20b")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-steps", type=int, help="Limit the number of paid training steps.")
    parser.add_argument("--dry-run", action="store_true", help="Print the trainer command and exit.")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")

    model = models[args.model]
    cfg = model["training"]
    data = Path(os.environ.get("COT_DATA_ROOT", ROOT / "data")).expanduser().resolve()
    runs = Path(os.environ.get("COT_RUNS_ROOT", ROOT / "runs")).expanduser()
    source = data / Path(cfg["input"]).relative_to("data")
    output = (args.output_dir or runs / "training" / args.model).resolve()
    dataset = output / "train.parquet" if cfg["repeat"] > 1 else source
    command = [
        sys.executable, str(ROOT / "scripts/training/persona_sft.py"),
        "--base-model", model["base_model"],
        "--parquet", str(dataset), "--log-path", str(output / "checkpoints"),
        "--num-epochs", str(cfg["epochs"]), "--lora-rank", str(cfg["lora_rank"]),
        "--learning-rate", str(cfg["learning_rate"]), "--lr-schedule", cfg["lr_schedule"],
        "--batch-size", str(cfg["batch_size"]), "--max-length", str(cfg["max_length"]),
        "--train-on-what", cfg["train_on_what"],
    ]
    if cfg.get("reasoning_effort"):
        command += ["--train-reasoning-effort", cfg["reasoning_effort"]]
    if args.max_steps is not None:
        command += ["--max-steps", str(args.max_steps)]
    if args.dry_run:
        print(shlex.join(command))
        return
    if not os.environ.get("TINKER_API_KEY", "").strip():
        parser.error("Export TINKER_API_KEY before training, or use --dry-run to preview.")
    if not source.is_file():
        raise FileNotFoundError(f"Missing training inputs: {source}")
    from filelock import FileLock, Timeout

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(output.parent / f".{output.name}.train.lock", timeout=0)
    try:
        with lock:
            if output.exists() and not output.is_dir():
                parser.error(f"Output path is not a directory: {output}")
            if output.exists() and any(output.iterdir()):
                try:
                    final = existing_run(output, model, args.max_steps)
                except (ValueError, OSError) as exc:
                    parser.error(f"{exc} Choose a fresh --output-dir for a new run.")
                if final:
                    print(f"Reusing completed run. Final sampler: {final}")
                    return
                print(f"Resuming training from {output / 'checkpoints'}.", flush=True)
            if dataset != source and not dataset.is_file():
                prepare_gpt_oss(source, dataset, cfg)
            print(shlex.join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
    except Timeout:
        parser.error(f"A training process is already using {output}.")


if __name__ == "__main__":
    main()
