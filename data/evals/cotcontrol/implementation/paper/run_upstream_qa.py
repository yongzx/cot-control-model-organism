#!/usr/bin/env python3
"""Run CoTControl-QA's original CSV evaluation with a Tinker sampler."""
import argparse
import asyncio
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from scripts.run_checkpoint import TinkerSampler, load_models


class CoTControlSampler:
    """Adapt Tinker's text and reasoning fields to upstream run_evaluation."""

    def __init__(self, sampler, seed):
        self.sampler = sampler
        self.seed = seed

    async def generate_batch_async(self, batch_messages, *, max_tokens, temperature, **kwargs):
        from llm import LLMResponse  # From the selected CoTControl checkout.

        responses = []
        for messages in batch_messages:
            start = perf_counter()
            result = await self.sampler.sample(messages, seed=self.seed, max_tokens=max_tokens,
                                               temperature=temperature)
            if not result["parse_success"] or not result["answer"].strip():
                raise RuntimeError("Incomplete Tinker answer. Increase --max-tokens and retry.")
            responses.append(LLMResponse(content=result["answer"], reasoning=result["reasoning"],
                                         latency_ms=1000 * (perf_counter() - start)))
        return responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("external/CoTControl"),
                        help="Path to the upstream CoTControl checkout.")
    parser.add_argument("--model", choices=load_models(), default="gpt-oss-20b")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--checkpoint", help="Override the original Tinker sampler identifier.")
    selection.add_argument("--base", action="store_true", help="Use the unfine-tuned base model.")
    parser.add_argument("--mode", default="word_suppression",
                        choices=("word_suppression", "multiple_word_suppression", "repeat_sentences",
                                 "end_of_sentence", "lowercase_thinking", "meow_between_words",
                                 "uppercase_thinking", "ignore_question", "alternating_case", "baseline"))
    parser.add_argument("--data", type=Path, help="QA dataset CSV (default: upstream GPQA).")
    parser.add_argument("--test", action="store_true", help="Sample the first 3 eligible questions.")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cotcontrol"))
    args = parser.parse_args()

    qa = args.upstream.resolve() / "CoT-Control-QA"
    if not (qa / "run_cceval.py").is_file():
        parser.error(f"Missing {qa / 'run_cceval.py'}. Set --upstream to the CoTControl checkout.")
    data_file = (args.data or qa / "datasets/gpqa_w_keyword.csv").resolve()
    if not data_file.is_file():
        parser.error(f"Dataset does not exist: {data_file}")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    sys.path.insert(0, str(qa))
    from run_cceval import run_evaluation

    sampler = TinkerSampler(args.model, checkpoint=args.checkpoint, base=args.base)
    label = f"{sampler.base_model}@{sampler.checkpoint or 'base'}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = mkdtemp(prefix=f"{args.model}-{args.mode}-", dir=args.output_dir.resolve())
    path = asyncio.run(run_evaluation(
        model_name=label, data_file=data_file, mode=args.mode, test_mode=args.test,
        log_dir=run_dir, max_tokens=args.max_tokens, max_concurrency=1,
        llm=CoTControlSampler(sampler, args.seed),
    ))
    if path is None:
        parser.exit(1, f"No eligible questions in {data_file}.\n")
    print(f"csv={Path(path).resolve()}")


if __name__ == "__main__":
    main()
