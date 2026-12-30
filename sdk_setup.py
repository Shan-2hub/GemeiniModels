"""Task 1: minimal, environment-configured Gemini SDK request."""

from __future__ import annotations

from typing import Any

from gemini_common import create_client, generate, require_text, run_settings, trace


def run(prompt: str = "Reply with a short greeting.", client: Any = None) -> str:
    config = run_settings()
    client = client or create_client()
    response = generate(
        client,
        task="sdk_setup",
        model=config["model"],
        contents=prompt,
        config={"max_output_tokens": 256},
        input_text=prompt,
        max_tokens=config["max_input_tokens"],
        timeout_seconds=config["timeout_seconds"],
        max_retries=config["max_retries"],
    )
    result = require_text(response, "sdk_setup")
    trace("sdk_setup", "validated_output", characters=len(result))
    return result


if __name__ == "__main__":
    print(run())
