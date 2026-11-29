# Reproduce the persona-rewriting step

Start with solved math problems. Each JSONL row needs a unique string `id`, a user message with the question in `content`, and an assistant message with a verified solution in `thinking` and its final answer in `content`. The [two-row example](example.jsonl) shows the input format. For the published training runs, use the [released Parquets](../README.md).

Run these commands from the repository root with Python 3.12 and the [release dependencies](../../../requirements.txt).

```bash
python data/training/persona-rewriting/create_dataset.py prepare data/training/persona-rewriting/example.jsonl
python data/training/persona-rewriting/create_dataset.py rewrite
python data/training/persona-rewriting/create_dataset.py build
```

1. **Prepare** assigns one persona per complete source conversation and writes `runs/persona_rewriting/inputs.jsonl`. Replace the example path with your JSONL. The [sampler](personas.py) uses seed 1105. Assignments depend on both input order and dataset size.
2. **Rewrite** sends each solved problem and its assigned persona to GPT-5.5 using the [original teacher prompt](teacher.py), low reasoning effort, and low text verbosity. This step requires `OPENAI_API_KEY` and incurs API charges. Successful rewrites are cached in `rewrites.sqlite3`. Rerun the command after an interruption to request only missing rewrites.
3. **Build** writes `runs/persona_rewriting/train.parquet`. The user message asks for reasoning in the assigned voice. The assistant’s `thinking` contains the rewrite and its `content` retains the source answer, even if the teacher returned a different answer. The command reports how many answers differed. [Training prompt and export code](dataset.py)

Pass the same `--run-dir PATH` to each command to keep separate runs. To make a held-out set, pass `--test-size N` to `build`. It writes `test.parquet` alongside the training file and stratifies by persona type and form with seed 508.

## Reproducing the published data

The experiment started with 16,412 verified Big-Math conversations. The original pre-rewrite JSONL is separate from the released training data. Its SHA-256 is `2a24efd89acfd81c5abccd961aded9db8b673c4b91db8beb62b6ed5f2f50b0fd`. The Kimi run used the 15,412 examples left after a 1,000-example holdout. GPT-OSS used a further selection of 1,000 examples, repeated 15 times.

Fresh teacher generations can differ. This builder requires a nonempty JSON rewrite and final answer. The historical run also retained some malformed responses as raw text. The [released datasets and hashes](../README.md) preserve the exact training inputs.
