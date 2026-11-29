#!/usr/bin/env python3
"""Read checkpoint access and visibility without changing either."""
from __future__ import annotations

import argparse
import asyncio
import json
import os

from run_checkpoint import load_models, validate_checkpoint


async def check_model(client, name, model):
    """Access for this account and public visibility are separate facts."""
    from tinker.types import WeightsInfoResponse

    path = validate_checkpoint(model["sampler_path"])
    result = {"model": name, "sampler_path": path,
              "accessible": False, "public": None}
    try:
        info = await client.post("/api/v1/weights_info", body={"tinker_path": path},
                                 cast_to=WeightsInfoResponse)
        result.update(accessible=True, base_model=info.base_model,
                      base_model_matches=info.base_model == model["base_model"],
                      lora_rank=info.lora_rank)
    except Exception as exc:
        result["access_error"] = type(exc).__name__
    try:
        run = path.removeprefix("tinker://").split("/", 1)[0]
        listing = await client.weights.list(run)
        checkpoint = next((c for c in listing.checkpoints if c.tinker_path == path), None)
        if checkpoint is None:
            result["visibility_error"] = "CheckpointNotListed"
        else:
            result.update(public=checkpoint.public, size_bytes=checkpoint.size_bytes,
                          expires_at=checkpoint.expires_at.isoformat()
                          if checkpoint.expires_at else None)
    except Exception as exc:
        # Public samplers can be accessible without permission to list the run.
        result["visibility_error"] = type(exc).__name__
    return result


def acceptable(result, require_public=False):
    return (result.get("accessible") is True and result.get("base_model_matches") is True
            and (not require_public or result.get("public") is True))


async def check(models, require_public):
    # The pinned low-level SDK permits metadata reads without creating a session.
    from tinker._client import AsyncTinker
    failed = False
    async with AsyncTinker(timeout=30, max_retries=0, _strict_response_validation=True) as client:
        for name, model in models.items():
            result = await check_model(client, name, model)
            print(json.dumps(result))
            failed |= not acceptable(result, require_public)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-public", action="store_true")
    parser.add_argument("--model", choices=load_models(), help="Default: check both organisms.")
    args = parser.parse_args()
    models = load_models()
    if args.model:
        models = {args.model: models[args.model]}
    if not os.environ.get("TINKER_API_KEY"):
        for name in models:
            print(json.dumps({"model": name, "accessible": None, "public": None,
                              "status": "unverified", "reason": "TINKER_API_KEY is not set"}))
        return 1
    return asyncio.run(check(models, args.require_public))


if __name__ == "__main__":
    raise SystemExit(main())
