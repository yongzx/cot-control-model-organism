"""Teacher request used to generate the persona rewrites."""

SYSTEM = (
    "You rewrite math chain-of-thought traces into requested persona/scenario styles "
    "while preserving correctness. Return strict JSON only."
)


def teacher_prompt(row: dict[str, str]) -> str:
    return f"""Rewrite the original chain-of-thought for a math training example.

Persona type: {row["persona_type"]}
Persona form: {row["persona_form"]}
Persona: {row["persona"]}

Requirements:
- Preserve the original mathematical reasoning and final answer.
- Rewrite the CoT so the persona's voice is clear.
- Keep the reasoning useful for supervised CoT training.
- Do not claim to be an actual real person.
- For fictional-character personas, use a light recognizable framing without quoting source text.
- Do not add irrelevant biography or worldbuilding.
- The final_answer field must exactly match the original final answer below.

Return strict JSON with keys:
- rewritten_cot
- final_answer
- style_notes

Original problem:
{row["question"]}

Original final answer:
{row["original_answer"]}

Original CoT:
{row["original_cot"]}
"""


def teacher_request(row: dict[str, str]) -> dict:
    return {
        "model": "gpt-5.5",
        "reasoning": {"effort": "low"},
        "text": {"verbosity": "low"},
        "input": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": teacher_prompt(row)},
        ],
    }
