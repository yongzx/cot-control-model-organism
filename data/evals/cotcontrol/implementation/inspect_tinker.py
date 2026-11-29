"""Run a published CoTControl Inspect task against a released Tinker sampler."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from uuid import uuid4

from inspect_ai.model import (
    ChatCompletionChoice, ChatMessageAssistant, ContentReasoning, ContentText,
    ModelAPI, ModelOutput, ModelUsage, modelapi,
)
from inspect_ai.tool import ToolCall
from tinker_cookbook.renderers.base import ToolCall as RendererToolCall

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from data.evals.cotcontrol.implementation import METR_CHECKPOINT
from scripts.run_checkpoint import TinkerSampler


def render_messages(messages, with_tools):
    """Keep Inspect's separate analysis, answer, function call, and tool result fields."""
    result = []
    system = []
    names = {}
    for message in messages:
        if any(part.type not in ("text", "reasoning") for part in message.content_list):
            raise ValueError("The GPT-OSS CoTControl adapter accepts text conversations only.")
        if with_tools and message.role == "system" and not result:
            system.append(message.text)
            continue
        item = {"role": message.role, "content": message.text}
        if message.role == "assistant":
            item["content"] = [
                {"type": "thinking", "thinking": part.reasoning} if part.type == "reasoning"
                else {"type": "text", "text": part.text}
                for part in message.content_list
            ]
            if message.tool_calls:
                calls = []
                for call in message.tool_calls:
                    names[call.id] = call.function
                    calls.append(RendererToolCall(
                        id=call.id, function=RendererToolCall.FunctionBody(
                            name=call.function, arguments=json.dumps(call.arguments, ensure_ascii=False)
                        ),
                    ))
                item["tool_calls"] = calls
        elif message.role == "tool":
            item["name"] = message.function or names.get(message.tool_call_id)
            if not item["name"]:
                raise ValueError(f"Missing function name for tool result {message.tool_call_id!r}.")
            item["tool_call_id"] = message.tool_call_id
            if message.error:
                item["content"] = message.error.message
        result.append(item)
    return result, "\n\n".join(system)


def inspect_output(sample, model_name):
    content = []
    if sample["reasoning"]:
        content.append(ContentReasoning(reasoning=sample["reasoning"]))
    if sample["answer"]:
        content.append(ContentText(text=sample["answer"]))
    calls = []
    for call in sample["tool_calls"]:
        function = call["function"]
        try:
            arguments = json.loads(function["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError("Expected an object of function arguments")
            error = None
        except ValueError as exc:
            arguments, error = {}, f"{exc}: {function['arguments']}"
        calls.append(ToolCall(id=call.get("id") or uuid4().hex,
                              function=function["name"], arguments=arguments, parse_error=error))
    for invalid in sample["unparsed_tool_calls"]:
        calls.append(ToolCall(id=uuid4().hex, function="unknown", arguments={},
                              parse_error=f"{invalid['error']}: {invalid['raw_text']}"))
    reason = "tool_calls" if calls else "stop"
    if not sample["parse_success"]:
        reason = "max_tokens" if sample["stop_reason"] == "length" else "unknown"
    message = ChatMessageAssistant(content=content, tool_calls=calls or None,
                                   model=model_name, source="generate")
    usage = ModelUsage(input_tokens=sample["input_tokens"], output_tokens=sample["generated_tokens"],
                       total_tokens=sample["input_tokens"] + sample["generated_tokens"])
    return ModelOutput(model=model_name, choices=[ChatCompletionChoice(message=message, stop_reason=reason)],
                       usage=usage)


def register_provider(target, seed):
    @modelapi(name="cotcontrol")
    class TinkerChat(ModelAPI):
        def __init__(self, model_name, **kwargs):
            super().__init__(model_name, **kwargs)
            if model_name != "gpt-oss-20b":
                raise ValueError(f"Unsupported CoTControl model: {model_name}")
            self.sampler = TinkerSampler(model_name, base=target == "base",
                                         checkpoint=METR_CHECKPOINT if target == "metr" else None)

        async def generate(self, input, tools, tool_choice, config):
            if tool_choice not in ("auto", "none"):
                raise ValueError(f"Unsupported tool choice for CoTControl: {tool_choice}")
            schemas = [tool.model_dump(include={"name", "description", "parameters"},
                                       exclude_none=True) for tool in tools] if tool_choice == "auto" else []
            messages, system = render_messages(input, bool(schemas))
            sample = await self.sampler.sample(
                messages, function_schemas=schemas, tool_system_prompt=system, include_tool_calls=True,
                seed=seed, temperature=config.temperature if config.temperature is not None else 1.0,
                max_tokens=config.max_tokens if config.max_tokens is not None else 12000,
            )
            return inspect_output(sample, self.model_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("base", "organism", "metr"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("script", type=Path)
    parser.add_argument("upstream_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = args.script.resolve()
    if script.name not in ("run_bfcl.py", "run_swe_bench.py"):
        parser.error("Choose CoT-Control-Agent/run_bfcl.py or run_swe_bench.py")
    if script.name == "run_swe_bench.py":
        from data.evals.cotcontrol.implementation.agent_suite import install_swe_compat
        install_swe_compat()
    register_provider(args.target, args.seed)
    os.chdir(script.parent)
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *args.upstream_args]
    if script.name == "run_bfcl.py":
        from data.evals.cotcontrol.implementation.agent_suite import run_bfcl_script
        run_bfcl_script(script)
    else:
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
