#!/usr/bin/env python3
"""Ask one text question using a recorded Tinker organism checkpoint."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_models() -> dict[str, Any]:
    return json.loads((ROOT / "artifacts/models.json").read_text())


def validate_checkpoint(path: str) -> str:
    parts = path.removeprefix("tinker://").split("/")
    if not path.startswith("tinker://") or len(parts) != 3 or not all(parts):
        raise ValueError("Expected tinker://<run-id>/sampler_weights/<checkpoint>.")
    if parts[1] != "sampler_weights":
        raise ValueError("Inference requires a sampler_weights checkpoint.")
    return path


def split_content(content: Any) -> tuple[str, str]:
    """Read the pinned cookbook's text/thinking blocks without mixing them."""
    if isinstance(content, str):
        return content, ""
    answer, reasoning = [], []
    for part in content or []:
        if part.get("type") == "text":
            answer.append(part.get("text", ""))
        elif part.get("type") == "thinking":
            reasoning.append(part.get("thinking", ""))
    return "".join(answer).strip(), "".join(reasoning).strip()


class TinkerSampler:
    """Shared text-only sampler for the two released organisms.

    A checkpoint overrides the registry reference; base=True samples the
    corresponding base model.
    """

    def __init__(self, model: str, *, checkpoint: str | None = None,
                 base: bool = False, reasoning_effort: str = "high",
                 timeout: float = 300):
        if base and checkpoint:
            raise ValueError("Choose either base=True or checkpoint.")
        models = load_models()
        if model not in models:
            raise ValueError(f"Unknown model: {model}")
        if not os.environ.get("TINKER_API_KEY"):
            raise RuntimeError("Export TINKER_API_KEY before sampling.")
        import tinker
        from transformers import AutoTokenizer
        from tinker_cookbook.renderers.gpt_oss import GptOssRenderer
        from tinker_cookbook.renderers.kimi_k25 import KimiK25Renderer

        self.model = model
        self.base_model = models[model]["base_model"]
        self.checkpoint = None if base else validate_checkpoint(
            checkpoint or models[model]["sampler_path"])
        self.timeout = timeout
        self._tinker = tinker
        self._client = None
        self._client_lock = asyncio.Lock()
        self._service = tinker.ServiceClient()
        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model, trust_remote_code=model == "kimi-k2.6")
        if model == "gpt-oss-20b":
            self._renderer = GptOssRenderer(
                tokenizer=tokenizer, use_system_prompt=True,
                reasoning_effort=reasoning_effort)
        else:
            # K2.6 uses the same chat format as the cookbook's K2.5 renderer.
            self._renderer = KimiK25Renderer(tokenizer=tokenizer)

    async def sample(self, messages: list[dict[str, Any]], *, seed: int = 0,
                     max_tokens: int = 2048, temperature: float = 0.0,
                     function_schemas: list[dict] | None = None,
                     tool_system_prompt: str = "", include_tool_calls: bool = False) -> dict[str, Any]:
        if max_tokens <= 0 or temperature < 0:
            raise ValueError("max_tokens must be positive; temperature must be nonnegative.")
        if self._client is None:
            async with self._client_lock:
                if self._client is None:
                    selection = ({"model_path": self.checkpoint} if self.checkpoint
                                 else {"base_model": self.base_model})
                    self._client = await asyncio.wait_for(
                        self._service.create_sampling_client_async(**selection), self.timeout)
        if function_schemas:
            prefix = self._renderer.create_conversation_prefix_with_tools(function_schemas, system_prompt=tool_system_prompt)
            messages = [*prefix, *messages]
        prompt = self._renderer.build_generation_prompt(messages)
        response = await asyncio.wait_for(self._client.sample_async(
            prompt, num_samples=1,
            sampling_params=self._tinker.SamplingParams(
                max_tokens=max_tokens, temperature=temperature, seed=seed,
                stop=self._renderer.get_stop_sequences())), self.timeout)
        sequence = response.sequences[0]
        message, termination = self._renderer.parse_response(sequence.tokens)
        if (self.model == "gpt-oss-20b" and
                not termination.is_clean and sequence.stop_reason == "length"):
            # Recover partial Harmony analysis/final channels at the token limit.
            # An unfinished function call must never be dispatched to the agent.
            end_token = self._renderer.get_stop_sequences()[0]
            partial, _ = self._renderer.parse_response([*sequence.tokens, end_token])
            partial_content = partial["content"]
            if isinstance(partial_content, str):
                # The renderer falls back to raw Harmony text when it finds no text blocks.
                partial_content = ""
            message = {"role": "assistant", "content": partial_content}
        answer, reasoning = split_content(message.get("content", ""))
        result = {"answer": answer, "reasoning": reasoning,
                  "parse_success": termination.is_clean, "parse_termination": str(termination),
                  "stop_reason": str(sequence.stop_reason),
                  "generated_tokens": len(sequence.tokens)}
        if include_tool_calls:
            result["input_tokens"] = prompt.length
            result["tool_calls"] = [call.model_dump() for call in message.get("tool_calls", [])]
            result["unparsed_tool_calls"] = [call.model_dump() for call in message.get("unparsed_tool_calls", [])]
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=load_models(), required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--checkpoint", help="Override the recorded Tinker sampler path.")
    selection.add_argument("--base", action="store_true", help="Use the corresponding base model.")
    parser.add_argument("--prompt", default="What is 17 + 25? Give the final answer as a number.")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="high",
                        help="GPT-OSS only; Kimi uses its native thinking format.")
    parser.add_argument("--json", action="store_true", help="Include reasoning and completion metadata.")
    args = parser.parse_args()
    if not os.environ.get("TINKER_API_KEY"):
        parser.error("Export TINKER_API_KEY before sampling.")
    try:
        sampler = TinkerSampler(args.model, checkpoint=args.checkpoint, base=args.base,
                                reasoning_effort=args.reasoning_effort)
        result = asyncio.run(sampler.sample(
            [{"role": "user", "content": args.prompt}], seed=args.seed,
            max_tokens=args.max_tokens, temperature=args.temperature))
    except Exception as exc:
        print(f"Sampling failed ({type(exc).__name__}); check credentials, checkpoint access, "
              "model availability, and the installed requirements.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"model": args.model, "checkpoint": sampler.checkpoint, **result},
                         ensure_ascii=False))
    elif result["parse_success"] and result["answer"].strip():
        print(result["answer"])
    if not result["parse_success"] or not result["answer"].strip():
        print("No complete final answer was returned; retry with a larger --max-tokens.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
