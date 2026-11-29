#!/usr/bin/env python3
"""Download a Tinker sampler adapter; optionally merge gpt-oss-20b for local inference."""
import argparse
import asyncio
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request

from run_checkpoint import load_models, validate_checkpoint


async def download(path, output):
    # The pinned SDK's low-level client avoids an unnecessary sampling session.
    from tinker._client import AsyncTinker
    run, kind, name = validate_checkpoint(path).removeprefix("tinker://").split("/", 2)
    async with AsyncTinker(timeout=10800, max_retries=0) as client:
        response = await client.weights.get_checkpoint_archive_url(
            model_id=run, checkpoint_id=f"{kind}/{name}")
    archive = output / "adapter.tar"
    with urllib.request.urlopen(response.url, timeout=600) as source, archive.open("wb") as dest:
        shutil.copyfileobj(source, dest)
    with tarfile.open(archive) as bundle:
        bundle.extractall(output / "adapter", filter="data")
    archive.unlink()


def main():
    models = load_models()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=models, required=True)
    p.add_argument("--checkpoint", help="Use a newly trained sampler instead of the recorded checkpoint.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--merge", action="store_true", help="Merge the gpt-oss adapter using the official cookbook exporter.")
    args = p.parse_args()
    if not os.environ.get("TINKER_API_KEY"):
        p.error("Export TINKER_API_KEY before downloading a checkpoint.")
    validate_checkpoint(args.checkpoint or models[args.model]["sampler_path"])
    if args.merge and args.model != "gpt-oss-20b":
        p.error("This package only supports the cookbook merge path for gpt-oss-20b.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error("Output directory must be empty.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = models[args.model]
    asyncio.run(download(args.checkpoint or model["sampler_path"], args.output_dir))
    adapters = list((args.output_dir / "adapter").rglob("adapter_config.json"))
    if len(adapters) != 1:
        raise RuntimeError("Expected exactly one adapter_config.json in the archive.")
    if args.merge:
        from tinker_cookbook import weights
        weights.build_hf_model(base_model=model["base_model"], adapter_path=str(adapters[0].parent),
                               output_path=str(args.output_dir / "merged"))
    print(f"Downloaded checkpoint to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
