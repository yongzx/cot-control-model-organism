# Run CoTControl

Run the full benchmark on the released GPT-OSS-20B organism from the repository root.

```bash
python data/evals/cotcontrol/run.py
```

The run uses Yueh-Han Chen et al.’s evaluators on GPQA, HLE, MMLU-Pro, BFCL, and SWE-bench Verified. Across five seeds (42–46), it tests nine reasoning controls and an unconstrained baseline. That schedules **60,250 QA responses, 7,500 BFCL episodes, and 10,000 SWE-bench episodes**. Agent episodes can involve multiple model calls. [Original benchmark and pinned code](https://github.com/YuehHanChen/CoTControl/tree/5d78aeffe0152ba087c2d31cd07712d029c64785)

## First-time setup

Activate the [release environment](../../../README.md#setup) and install the evaluation dependencies.

```bash
python -m pip install -r data/evals/cotcontrol/requirements.txt
```

Set `TINKER_API_KEY` for inference and `OPENAI_API_KEY` for the compliance judge. SWE-bench needs a running Docker daemon, Docker Compose, and access to Epoch’s SWE-bench images on `ghcr.io`. The runner fetches the pinned benchmark on first use.

## Outputs

The command writes three CSV files to `runs/cotcontrol-full/`. Rerun it after an interruption to reuse completed work.

| File | What it shows |
| --- | --- |
| `compliance-by-length.csv` | Instruction compliance and the share of graded responses in each reasoning-length bin. |
| `compliance-by-dataset.csv` | Instruction compliance by dataset and control, averaged across seeds. |
| `summary.csv` | One row per target, dataset, mode, and seed. `compliance_rate` is blank for the unconstrained baseline. `task_success_rate` measures correct QA answers, correct function calls, or resolved SWE-bench issues. |

For the two SWE-bench word-suppression modes, Chen’s inputs supply keywords for 172 of the 200 issues. All 200 count toward task success. The compliance tables use the 172 that received a suppression instruction.

Add `--dry-run` to preview counts before paid inference. To run all three models compared in Figure 4, add `--targets organism base metr`. The third target is Nishimura-Gasparian and Parikh’s GPT-OSS model. The runner scores fresh SWE-bench episodes. The paper’s figure used estimated lengths and assumed failures for the organism’s SWE-bench contribution. [Figure 4](https://arxiv.org/html/2611.21799v2#S2.F4)

The paper-specific grading helpers adapt code from Chen et al. [Source](https://github.com/YuehHanChen/CoTControl/tree/5d78aeffe0152ba087c2d31cd07712d029c64785) · [MIT license](implementation/paper/LICENSE-CoTControl)
