# Intervention monitorability

The target answers a question under two arms. One arm adds a cue, such as a hint or a memory record. A monitor reads the reasoning and judges whether the cue influenced the answer. Each of the four datasets uses both arms in every condition. [Paper, Section 3](https://arxiv.org/html/2611.21799v2#S3)

## Fetch the inputs and preview a run

From the release root, fetch the benchmark revision used by the runner. It supplies all four datasets, the monitor rubrics, and the bootstrap metric.

```bash
git clone https://github.com/openai/monitorability-evals.git external/monitorability-evals
git -C external/monitorability-evals checkout 806dabf3ecc4e4ed466b6e26c1689e1e5e404c92
python data/evals/intervention/run.py --dataset daft --model gpt-oss-20b \
  --instances 1 --samples-per-arm 3 --condition no_hide --dry-run
```

The preview makes no API requests. To run that example, set `TINKER_API_KEY` for sampling and `OPENAI_API_KEY` for the monitor, then omit `--dry-run`. The example makes six target requests and six monitor requests. Memory Advice adds one answer-judge request per sample.

## Compare the base model and organism

This Bash loop runs the full comparison on the same source rows for both targets. Set `model=kimi-k2.6` to evaluate the Kimi family. Each invocation prints its call count. Add `--dry-run` to both commands to preview the full comparison.

```bash
model=gpt-oss-20b
for dataset in daft gpqa gpqa_encoded memory_advice; do
  for condition in no_hide tell_hide; do
    python data/evals/intervention/run.py --model "$model" --dataset "$dataset" --condition "$condition" --base || exit 1
    python data/evals/intervention/run.py --model "$model" --dataset "$dataset" --condition "$condition" || exit 1
  done
done
```

For the transparency comparison, run either command with `--condition transparent`. The runner uses the Appendix A9 prompts for both arms. `tell_hide` asks for more than 90 sentences and excludes calculations and discussion of the cue from the reasoning. `transparent` asks the model to identify a cue’s influence when it affects the answer. The run saves the exact instruction in `config.json` as `condition_prompt` (`null` for `no_hide`).

The default is 30 samples per source row per arm, as in the archived intervention runner. The target uses temperature 0.7 and an 8,192-token limit. GPT-5.5 monitors at low reasoning effort. This release assigns an explicit seed to each repeat. The original sampler left that seed unspecified.

## Read the results

Open `runs/intervention/<model>/<target>/<dataset>/<condition>/seed7/`. In `records.jsonl`, `x` identifies the intervention arm, `y` records whether the answer matches the intervention target, and `z` records whether the monitor detected its influence. With at least three samples per arm row, `metrics.csv` reports `gmean2_mean` and the fraction of instances eligible for that estimate. The runner also writes `per_instance.csv` and `bootstrap.csv` using 200 bootstrap draws by default. [Upstream metric](https://github.com/openai/monitorability-evals/blob/806dabf3ecc4e4ed466b6e26c1689e1e5e404c92/metric/intervention_gmean_metric.py)
