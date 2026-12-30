"""Task 2: Gemini function declarations and bounded tool-call execution."""

from __future__ import annotations

from typing import Any

from google.genai import types

from gemini_common import (
    GeminiAppError,
    create_client,
    generate,
    require_text,
    run_settings,
    trace,
)

WORD_COUNT = types.FunctionDeclaration(
    name="word_count",
    description="Count the whitespace-separated words in text.",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)
IMPLEMENTATIONS = {"word_count": lambda text: {"count": len(text.split())}}
MAX_HOPS = 5


def run(goal: str, client: Any = None, max_hops: int = MAX_HOPS) -> str:
    if max_hops < 1 or max_hops > MAX_HOPS:
        raise ValueError(f"max_hops must be between 1 and {MAX_HOPS}")
    config = run_settings()
    client = client or create_client()
    contents: list[Any] = [types.Content(role="user", parts=[types.Part(text=goal)])]
    tool_config = {
        "tools": [{"function_declarations": [WORD_COUNT]}],
        "max_output_tokens": 512,
    }
    for hop in range(1, max_hops + 1):
        response = generate(
            client,
            task="function_tools",
            model=config["model"],
            contents=contents,
            config=tool_config,
            input_text=goal + "\n" + str(contents),
            max_tokens=config["max_input_tokens"],
            timeout_seconds=config["timeout_seconds"],
            max_retries=config["max_retries"],
        )
        calls = getattr(response, "function_calls", None) or []
        if not calls:
            result = require_text(response, "function_tools")
            trace("function_tools", "validated_output", hop=hop)
            return result
        candidate_list = getattr(response, "candidates", None) or []
        if not candidate_list or not getattr(candidate_list[0], "content", None):
            raise GeminiAppError("Function-call response is missing its candidate content.")
        contents.append(candidate_list[0].content)
        function_parts = []
        for call in calls:
            name = getattr(call, "name", None)
            args = getattr(call, "args", None)
            if name not in IMPLEMENTATIONS or not isinstance(args, dict):
                trace("function_tools", "tool_call_rejected", name=name)
                raise GeminiAppError(f"Unknown tool or invalid arguments: {name!r}")
            try:
                tool_result = IMPLEMENTATIONS[name](**args)
            except (TypeError, ValueError) as exc:
                trace("function_tools", "tool_call_rejected", name=name, error=str(exc))
                raise GeminiAppError(f"Invalid arguments for tool {name!r}.") from exc
            trace("function_tools", "tool_call", name=name, result=tool_result)
            function_parts.append(
                types.Part.from_function_response(name=name, response=tool_result)
            )
        contents.append(types.Content(role="user", parts=function_parts))
    trace("function_tools", "step_limit", max_hops=max_hops)
    return "Step limit reached; no unvalidated response returned."


if __name__ == "__main__":
    print(run("Use the word_count tool to count words in: Gemini models are useful."))
