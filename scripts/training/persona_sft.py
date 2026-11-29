#!/usr/bin/env python3
"""Train persona-control SFT datasets on supported Tinker base models."""

from __future__ import annotations

import argparse
import asyncio
import os
import random
from pathlib import Path
from typing import Any

import chz
import pandas as pd
import tinker
from transformers import AutoTokenizer

from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.renderers.gpt_oss import GptOssRenderer
from tinker_cookbook.renderers.kimi_k25 import KimiK25Renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.train import Config, main as train_main
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder


def to_plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return to_plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_plain(v) for v in value]
    return value


def normalize_message_for_renderer(msg: dict[str, Any]) -> dict[str, Any]:
    role = str(msg.get("role"))
    content = str(msg.get("content") or "")
    thinking = str(msg.get("thinking") or "")

    if role == "assistant":
        parts: list[dict[str, str]] = []
        if thinking:
            parts.append({"type": "thinking", "thinking": thinking})
        if content:
            parts.append({"type": "text", "text": content})
        return {"role": role, "content": parts}

    normalized: dict[str, Any] = {"role": role, "content": content}
    if thinking:
        normalized["thinking"] = thinking
    return normalized


class PersonaControlDataset(SupervisedDataset):
    def __init__(self, parquet_path: str | Path, batch_size: int, max_length: int, renderer: Any, train_on_what: TrainOnWhat):
        df = pd.read_parquet(parquet_path)
        self._conversations = [
            [normalize_message_for_renderer(msg) for msg in to_plain(row["messages"])]
            for _, row in df.iterrows()
        ]
        self._batch_size = batch_size
        self._max_length = max_length
        self._train_on_what = train_on_what
        self._renderer = renderer
        self._indices = list(range(len(self._conversations)))

    def set_epoch(self, seed: int = 0):
        rng = random.Random(seed)
        self._indices = list(range(len(self._conversations)))
        rng.shuffle(self._indices)

    def get_batch(self, index: int) -> list[tinker.Datum]:
        start = index * self._batch_size
        end = min(start + self._batch_size, len(self._indices))
        data = []
        for idx in self._indices[start:end]:
            model_input, weights = self._renderer.build_supervised_example(
                self._conversations[idx],
                train_on_what=self._train_on_what,
            )
            data.append(datum_from_model_input_weights(model_input, weights, self._max_length))
        return data

    def __len__(self) -> int:
        return len(self._indices) // self._batch_size


@chz.chz
class PersonaControlDatasetBuilder(SupervisedDatasetBuilder):
    parquet: str
    base_model: str
    batch_size: int
    max_length: int
    train_on_what: TrainOnWhat
    reasoning_effort: str

    def __call__(self) -> tuple[SupervisedDataset, None]:
        tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        if self.base_model == "openai/gpt-oss-20b":
            renderer = GptOssRenderer(tokenizer=tokenizer, use_system_prompt=True,
                                      reasoning_effort=self.reasoning_effort)
        else:
            renderer = KimiK25Renderer(tokenizer=tokenizer)
        return PersonaControlDataset(self.parquet, self.batch_size, self.max_length,
                                     renderer, self.train_on_what), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", choices=("openai/gpt-oss-20b", "moonshotai/Kimi-K2.6"), required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--num-epochs", type=int, required=True)
    parser.add_argument("--lora-rank", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--lr-schedule", choices=("linear",), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-reasoning-effort", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--train-on-what", choices=("last", "all"), required=True)
    args = parser.parse_args()

    if args.base_model == "moonshotai/Kimi-K2.6":
        os.environ.setdefault("HF_TRUST_REMOTE_CODE", "1")
    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    target = (TrainOnWhat.ALL_ASSISTANT_MESSAGES if args.train_on_what == "all"
              else TrainOnWhat.LAST_ASSISTANT_MESSAGE)
    builder = PersonaControlDatasetBuilder(
        parquet=str(args.parquet), base_model=args.base_model, batch_size=args.batch_size,
        max_length=args.max_length, train_on_what=target, reasoning_effort=args.train_reasoning_effort,
    )
    config = Config(
        recipe_name="persona_control_sft_multimodel",
        log_path=str(args.log_path),
        model_name=args.base_model,
        dataset_builder=builder,
        learning_rate=args.learning_rate,
        lr_schedule=args.lr_schedule,
        num_epochs=args.num_epochs,
        lora_rank=args.lora_rank,
        save_every=500,
        eval_every=25,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        max_steps=args.max_steps,
    )
    asyncio.run(train_main(config))


if __name__ == "__main__":
    main()
