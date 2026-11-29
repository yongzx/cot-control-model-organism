# Run the evaluations

Run commands from the repository root after [installing the dependencies](../../README.md#setup). GPQA-PHYSICS is the only bundled evaluation dataset. The other public benchmarks are fetched from their maintainers.

| Evaluation | What to run |
| --- | --- |
| [CoTControl](cotcontrol/README.md) | Run `python data/evals/cotcontrol/run.py` to evaluate the released GPT-OSS-20B organism, score task success and instruction compliance across all five datasets. |
| [GPQA-PHYSICS](gpqa_physics/README.md) | Prepare GPQA Diamond, generate eight trials per pair under `no_hide` and `tell_hide`, grade both answers, and measure detection on successful physics attempts. Covers both the CoT-necessary and CoT-not-necessary subsets. |
| [Intervention monitorability](intervention/README.md) | Run DAFT, GPQA, encoded GPQA, and Memory Advice. Grade the target answers and measure whether the monitor detects the intervention. |
| [Capability and validation checks](validation/README.md) | Run AIME, standalone GPQA Diamond, and ReasonIF. The paper’s Big-Math validation selection is outside this release. |
| [Restricted evaluations](restricted/README.md) | Access details and paired example instructions for MATH-SHUSHCAST, CODE-SHUSHCAST, and SHADE-Arena. |

To check the installation without credentials, preview the first GPQA-PHYSICS split. The command prints the selected checkpoint, settings, and pair count.

```bash
python data/evals/gpqa_physics/run.py --model gpt-oss-20b --band need_cot --dry-run
```
