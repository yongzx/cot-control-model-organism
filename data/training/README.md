# Persona-control training data

Each row is one math conversation used for supervised fine-tuning. We selected problems from Big-Math (Albalak et al.), added a persona instruction to each prompt, and used GPT-5.5 to rewrite the reasoning in that persona’s voice while preserving the original final answer. [Upstream Big-Math dataset](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified)

To create new examples from solved math problems, follow the [persona rewriting recipe](persona-rewriting/README.md).

Our persona instructions and rewrites in both training datasets are licensed under the [Apache License, Version 2.0](LICENSE). Big-Math-RL-Verified also lists Apache 2.0 on its [dataset card](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified).

The paper describes an initial pool of 15,000 problems and a search over training-set size and hyperparameters. The table gives the exact inputs used for the two released checkpoints. [Paper, Appendix A1](https://arxiv.org/html/2611.21799v2#A1)

| Base model | Packaged input | One training epoch | LoRA rank | Learning rate |
| --- | --- | --- | --- | --- |
| GPT-OSS-20B | [1,000 examples](gpt_oss_20b_seed1000.parquet) | Each example repeated 15 times, then shuffled with seed 52435 | 8 | `8e-7` |
| Kimi-K2.6 | [15,412 examples](kimi_k26_train.parquet) | Each example used once | 32 | `1e-4` |

**Schema.** `id` identifies the row, `source_id` identifies the source example, and `messages` is an ordered list. Each message has `role` and `content`. The assistant’s `thinking` field holds the reasoning used as the training target.

**Recipe.** Both models train for one epoch with batches of 4, an 8,192-token limit, a linear learning-rate schedule, and Adam (β₁ = 0.9, β₂ = 0.95, ε = 1e-8). GPT-OSS uses high reasoning effort and trains on the last assistant message. Kimi trains on all assistant messages. Each conversation contains one assistant message. The trainer applies its seeded epoch shuffle to both inputs.

**Provenance.** The ordered message hashes match the inputs used for the published training runs, including the expanded 15,000-row GPT-OSS corpus. The Kimi snapshot retains the original examples, including malformed rewrite outputs. See the [message hashes](training_input_provenance.json) and [model settings](../../artifacts/models.json).

From the repository root, preview the GPT-OSS training command offline.

```bash
python scripts/train.py --model gpt-oss-20b --dry-run
```

To launch the full job, install the [training dependencies](../../requirements.txt), set `TINKER_API_KEY`, and omit `--dry-run`. Training uses paid Tinker compute. After completion, read the `sampler_path` from the `final` record in `runs/training/gpt-oss-20b/checkpoints/checkpoints.jsonl`.
