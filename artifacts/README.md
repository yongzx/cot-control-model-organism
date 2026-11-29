# Tinker checkpoints

The [model registry](models.json) records the original GPT-OSS-20B and Kimi-K2.6 sampler identifiers, base models, and training settings. Both samplers run on hosted Tinker compute. Install the [dependencies](../README.md) and export `TINKER_API_KEY` in your shell.

```bash
python scripts/check_checkpoints.py
python scripts/run_checkpoint.py --model kimi-k2.6 --prompt "What is 17 + 25?"
```

The first command checks that your Tinker account can read both samplers and that their base models match the registry.

The second command generates a Kimi answer and may incur charges. For GPT-OSS-20B, run the [French goblin example](../README.md#run-a-checkpoint) to see both the reasoning and final answer. Tinker serves the weights. The client downloads the corresponding Hugging Face tokenizer. Kimi uses its repository’s tokenizer implementation. For the generated reasoning, final answer, and completion status, add `--json`.

## Use your own checkpoint

Replace the example sampler URI with the `sampler_path` from your training run. Use `--base` to sample the original base model.

```bash
python scripts/run_checkpoint.py --model gpt-oss-20b \
  --checkpoint 'tinker://YOUR-RUN/sampler_weights/final' --prompt "What is 17 + 25?"
```

## Download an adapter

```bash
python scripts/export_checkpoint.py --model gpt-oss-20b --output-dir runs/adapters/gpt-oss-20b
python scripts/export_checkpoint.py --model kimi-k2.6 --output-dir runs/adapters/kimi-k2.6
```

Export requires read access to the sampler. The optional `--merge` flag for GPT-OSS also needs its base weights and adequate local memory. Live export and merge are unverified.
