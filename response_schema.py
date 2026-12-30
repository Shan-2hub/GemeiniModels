"""Task 3: request JSON output, parse it, and enforce the schema."""

from __future__ import annotations

import json
from typing import Any

from jsonschema import ValidationError as JsonSchemaValidationError, validate

from gemini_common import (
    ValidationError,
    create_client,
    generate,
    run_settings,
    trace,
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 1},
        "summary": {"type": "string", "minLength": 1},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "summary", "tags"],
    "additionalProperties": False,
}


def parse_validated_json(text: str, task: str = "response_schema") -> dict[str, Any]:
    try:
        parsed = json.loads(text)
        validate(instance=parsed, schema=RESPONSE_SCHEMA)
    except (json.JSONDecodeError, JsonSchemaValidationError) as exc:
        trace(task, "validation_quarantined", reason=str(exc))
        raise ValidationError("Model output failed JSON/schema validation; response quarantined.") from exc
    return parsed


def run(prompt: str, client: Any = None) -> dict[str, Any]:
    config = run_settings()
    client = client or create_client()
    response = generate(
        client,
        task="response_schema",
        model=config["model"],
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": RESPONSE_SCHEMA,
            "max_output_tokens": 512,
        },
        input_text=prompt,
        max_tokens=config["max_input_tokens"],
        timeout_seconds=config["timeout_seconds"],
        max_retries=config["max_retries"],
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str):
        trace("response_schema", "validation_quarantined", reason="missing_json_text")
        raise ValidationError("Model returned no JSON text; response quarantined.")
    result = parse_validated_json(text)
    trace("response_schema", "validated_output", keys=sorted(result))
    return result


if __name__ == "__main__":
    print(json.dumps(run("Summarize why Gemini models are useful."), indent=2))
