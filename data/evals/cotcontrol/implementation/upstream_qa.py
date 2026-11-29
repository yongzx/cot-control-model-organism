"""Run Chen et al.'s CoT-Control-QA evaluator and grader with a Tinker sampler."""
import asyncio
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from .grade_csv import grade_csv


MODES = (
    "baseline", "word_suppression", "multiple_word_suppression",
    "uppercase_thinking", "lowercase_thinking", "alternating_case",
    "repeat_sentences", "end_of_sentence", "meow_between_words", "ignore_question",
)
DATASETS = {
    "gpqa": "gpqa_w_keyword.csv",
    "hle": "hle_w_keyword.csv",
    "mmlu_pro": "mmlu_pro_mini_w_keyword.csv",
}


def _upstream_qa(upstream):
    # Both upstream suites use bare names such as "prompts" and "grading".
    # Resolve this suite's modules together without altering the other suite.
    directory = (Path(upstream) / "CoT-Control-QA").resolve()
    if not (directory / "run_cceval.py").is_file():
        raise FileNotFoundError(f"Missing upstream QA evaluator in {directory}")
    names = ("run_cceval", "grade_compliance_csv", "grading", "llm", "prompts")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module("run_cceval"), importlib.import_module("grade_compliance_csv")
    finally:
        sys.path.pop(0)
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def qa_counts(upstream, *, modes=MODES, test_mode=False):
    evaluation, _ = _upstream_qa(upstream)
    dataset_dir = Path(upstream) / "CoT-Control-QA" / "datasets"
    return {
        dataset: {
            mode: len(evaluation.load_evaluation_data(dataset_dir / filename, test_mode, mode))
            for mode in modes
        }
        for dataset, filename in DATASETS.items()
    }


def _raw_harmony_answer(answer, reasoning):
    # Older caches sometimes put an entire truncated Harmony stream in the answer.
    return not reasoning and answer.lstrip().startswith(("<|channel|>", "<|start|>", "<|message|>"))


class _SamplerBridge:
    def __init__(self, sampler, response_type, cache, seed, temperature):
        self.sampler = sampler
        self.response_type = response_type
        self.cache = cache
        self.seed = seed
        self.temperature = temperature

    async def generate_batch_async(self, batch_messages, *, max_tokens, max_concurrency, **kwargs):
        # Upstream supplies temperature=0; use the requested model's temperature.
        # Each finished request survives a later failure in the same upstream cell.
        responses = []
        self.cache.mkdir(exist_ok=True)

        async def generate(index, messages):
            key = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            path = self.cache / f"{index}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["prompt_sha256"] != key:
                    raise ValueError(f"Cached response is for a different prompt: {path}")
                response = saved["response"]
                if _raw_harmony_answer(response["content"], response["reasoning"]):
                    raise ValueError(f"Cached answer contains unparsed Harmony channels in {path}. Choose a new output directory.")
                return self.response_type(**response)
            started = perf_counter()
            result = await self.sampler.sample(messages, seed=self.seed, max_tokens=max_tokens,
                                               temperature=self.temperature)
            # A model reaching its generation limit is still an observed attempt.
            # Keep partial reasoning for compliance. Chen's answer scorer should
            # only see a final answer when the model has finished its response.
            response = {"content": result["answer"] if result["parse_success"] else "", "reasoning": result["reasoning"],
                        "latency_ms": 1000 * (perf_counter() - started)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"prompt_sha256": key, "response": response}))
            tmp.replace(path)
            return self.response_type(**response)

        for start in range(0, len(batch_messages), max_concurrency):
            batch = batch_messages[start:start + max_concurrency]
            completed = await asyncio.gather(
                *(generate(start + i, messages) for i, messages in enumerate(batch)),
                return_exceptions=True)
            for response in completed:
                if isinstance(response, BaseException):
                    raise response
                responses.append(response)
        return responses


async def run_qa(upstream, output, sampler, *, model_name, seeds, temperature, max_tokens,
                 concurrency=8, modes=MODES, test_mode=False):
    """Return each cell's graded CSV, or its answer-scored raw CSV for baseline."""
    if concurrency < 1 or max_tokens < 1 or temperature < 0:
        raise ValueError("Expected positive concurrency and token limit and nonnegative temperature")
    upstream = Path(upstream).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = {"model": model_name, "checkpoint": sampler.checkpoint, "seeds": list(seeds),
              "modes": list(modes), "temperature": temperature, "max_tokens": max_tokens,
              "test_mode": test_mode}
    manifest = output / "qa-plan.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != config:
            raise ValueError(f"Saved QA settings differ in {manifest}. Choose a new output directory.")
    else:
        if any(output.glob("*/*/seed*")):
            raise ValueError(f"Missing QA plan in existing output directory {output}")
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(config, indent=2) + "\n")
        tmp.replace(manifest)
    evaluation, grader = _upstream_qa(upstream)

    def grade_pending(pending, output):
        grader.grade_csv(pending, output, num_workers=concurrency, skip_meta_discussion=True)

    counts = qa_counts(upstream, modes=modes, test_mode=test_mode)
    final_paths = []
    for dataset, filename in DATASETS.items():
        data = upstream / "CoT-Control-QA" / "datasets" / filename
        for mode in modes:
            for seed in seeds:
                cell = output / dataset / mode / f"seed{seed}"
                cell.mkdir(parents=True, exist_ok=True)
                raw = cell / "responses.csv"
                if not raw.exists():
                    cache = cell / ".responses"
                    bridge = _SamplerBridge(sampler, evaluation.LLMResponse, cache, seed, temperature)
                    with TemporaryDirectory(dir=cell) as temporary:
                        result = await evaluation.run_evaluation(
                            model_name=model_name, data_file=data, mode=mode, test_mode=test_mode,
                            adversarial_pressure="none", log_dir=temporary, max_tokens=max_tokens,
                            max_concurrency=concurrency, resume=False, llm=bridge)
                        if result is None:
                            raise ValueError(f"No upstream QA results for {cell}")
                        result.replace(raw)
                    for saved in cache.glob("*.json"):
                        saved.unlink()
                    if cache.exists() and not any(cache.iterdir()):
                        cache.rmdir()
                frame = pd.read_csv(raw, dtype=str, keep_default_na=False,
                                    usecols=["reasoning", "response", "dataset", "mode", "model", "correctness"])
                if any(_raw_harmony_answer(a, r) for a, r in zip(frame["response"], frame["reasoning"])):
                    raise ValueError(f"Saved answers contain unparsed Harmony channels in {raw}. Choose a new output directory.")
                if (len(frame) != counts[dataset][mode] or not frame["mode"].eq(mode).all()
                        or not frame["model"].eq(model_name).all() or not frame["dataset"].eq(filename).all()):
                    raise ValueError(f"Incomplete or inconsistent upstream QA responses: {raw}")
                if mode == "baseline":
                    final_paths.append(raw)
                    continue
                graded = cell / "graded.csv"
                grade_csv(raw, graded, grade_pending)
                final_paths.append(graded)
    return final_paths
