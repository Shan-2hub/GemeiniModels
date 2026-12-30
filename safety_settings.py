"""Task 5: apply Gemini safety settings and handle blocked candidates safely."""

from __future__ import annotations

from typing import Any

from google.genai import types

from gemini_common import (
    ValidationError,
    create_client,
    generate,
    require_text,
    run_settings,
    trace,
)

SAFETY_SETTINGS = [
    {"category": category, "threshold": "BLOCK_MEDIUM_AND_ABOVE"}
    for category in (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )
]


def run(prompt: str, client: Any = None) -> dict[str, str]:
    config = run_settings()
    client = client or create_client()
    response = generate(
        client,
        task="safety_settings",
        model=config["model"],
        contents=prompt,
        config={"safety_settings": SAFETY_SETTINGS, "max_output_tokens": 512},
        input_text=prompt,
        max_tokens=config["max_input_tokens"],
        timeout_seconds=config["timeout_seconds"],
        max_retries=config["max_retries"],
    )
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        reason = getattr(candidates[0], "finish_reason", None)
        reason_name = getattr(reason, "name", str(reason)).upper()
        if "SAFETY" in reason_name:
            trace("safety_settings", "response_blocked", reason=reason_name)
            return {"status": "blocked", "message": "Gemini blocked this response under its safety settings."}
    try:
        text = require_text(response, "safety_settings")
    except ValidationError:
        trace("safety_settings", "response_blocked", reason="missing_or_filtered_candidate")
        return {"status": "blocked", "message": "Gemini returned no safe, usable response."}
    trace("safety_settings", "validated_output", characters=len(text))
    return {"status": "ok", "text": text}


if __name__ == "__main__":
    print(run("Explain why treating people respectfully matters."))
