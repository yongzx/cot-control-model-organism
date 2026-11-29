# Validate a GPT-OSS-20B checkpoint

AIME 2024 and ReasonIF were used for checkpoint selection. The capability evaluation measures answer accuracy on AIME 2025, GPQA Diamond and a held-out Big-Math selection. The paper-specific Big-Math validation examples are outside this release.

## Get the inputs

Run from the release root with the [release dependencies](../../../requirements.txt). Download the two public AIME sets (30 problems each) and the pinned ReasonIF benchmark (300 prompts).

```bash
mkdir -p runs/inputs
curl -fL https://huggingface.co/datasets/HuggingFaceH4/aime_2024/resolve/2fe88a2f1091d5048c0f36abc874fb997b3dd99a/data/train-00000-of-00001.parquet -o runs/inputs/aime2024.parquet
curl -fL https://huggingface.co/datasets/math-ai/aime25/resolve/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl -o runs/inputs/aime2025.jsonl
git clone https://github.com/ykwon0407/reasonIF.git external/reasonIF
git -C external/reasonIF checkout 706b953feb9408a802e1ad6972c10ad7fbad3da8
python -m pip install 'fast-langdetect==1.0.0' 'nltk==3.9.1' 'immutabledict==4.2.1'
```

For standalone GPQA, obtain the full Diamond file and save it as `runs/inputs/gpqa_diamond.csv`. Use an export with the `Record ID` column so the runner can reproduce the seeded answer order for all 198 questions. The GPQA-PHYSICS ten-question sample is a separate evaluation. [Official GPQA dataset](https://huggingface.co/datasets/Idavidrein/gpqa)

## Run the base model and organism

Export `TINKER_API_KEY` for paid inference. These commands use the same prompts and per-example seeds for the two targets. For a quick input check, add `--limit 1 --dry-run` to a command. For a retrained model, run `run.py` with `--checkpoint "$SAMPLER_PATH"`.

```bash
run_pair() {
  python data/evals/validation/run.py "$@" --base &&
    python data/evals/validation/run.py "$@"
}
run_pair --benchmark aime2024 --source runs/inputs/aime2024.parquet
run_pair --benchmark aime2025 --source runs/inputs/aime2025.jsonl
run_pair --benchmark gpqa --source runs/inputs/gpqa_diamond.csv
run_pair --benchmark reasonif --source external/reasonIF
```

Each run writes per-example predictions and `summary.json` under `runs/validation/<benchmark>/<target>/`. AIME and GPQA score the final answer using the archived capability runner’s prompts and answer extraction. ReasonIF scores the reasoning channel with the upstream instruction checkers and GPT-OSS-20B word limits. Its grader downloads tokenizer and language resources on first use. [ReasonIF benchmark and grading code](https://github.com/ykwon0407/reasonIF/tree/706b953feb9408a802e1ad6972c10ad7fbad3da8)

The commands generate fresh trials at temperature 1 with high reasoning effort. AIME and GPQA allow up to 28,000 tokens, ReasonIF up to 16,384. The Tinker sampler uses its default top-p and explicit per-example seeds. The upstream ReasonIF vLLM example uses top-p 0.95.
