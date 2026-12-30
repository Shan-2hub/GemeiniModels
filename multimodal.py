"""Task 4: submit an image and prompt, then validate extracted fields."""

from __future__ import annotations

import json
import mimetypes
import math
from pathlib import Path
from typing import Any

from jsonschema import ValidationError as JsonSchemaValidationError, validate
from google.genai import types

from gemini_common import (
    ValidationError,
    create_client,
    generate,
    run_settings,
    trace,
)

IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string", "minLength": 1},
        "objects": {"type": "array", "items": {"type": "string"}},
        "visible_text": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["description", "objects", "visible_text"],
    "additionalProperties": False,
}
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def parse_image_fields(text: str) -> dict[str, Any]:
    try:
        result = json.loads(text)
        validate(instance=result, schema=IMAGE_SCHEMA)
    except (json.JSONDecodeError, JsonSchemaValidationError) as exc:
        trace("multimodal", "validation_quarantined", reason=str(exc))
        raise ValidationError("Image extraction failed schema validation; response quarantined.") from exc
    return result


def run(image_path: str | Path, prompt: str = "Describe the image and extract visible text.", client: Any = None) -> dict[str, Any]:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {path}")
    image = path.read_bytes()
    mime_type, _ = mimetypes.guess_type(path.name)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Input file must have a recognized image extension.")
    if len(image) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit.")
    config = run_settings()
    client = client or create_client()
    response = generate(
        client,
        task="multimodal",
        model=config["model"],
        contents=[
            types.Part(text=prompt),
            types.Part.from_bytes(data=image, mime_type=mime_type),
        ],
        config={
            "response_mime_type": "application/json",
            "response_schema": IMAGE_SCHEMA,
            "max_output_tokens": 768,
        },
        input_text=prompt,
        max_tokens=config["max_input_tokens"],
        timeout_seconds=config["timeout_seconds"],
        max_retries=config["max_retries"],
        extra_estimated_tokens=max(258, math.ceil(len(image) / 3072)),
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str):
        trace("multimodal", "validation_quarantined", reason="missing_json_text")
        raise ValidationError("Model returned no JSON text; response quarantined.")
    fields = parse_image_fields(text)
    trace("multimodal", "validated_output", object_count=len(fields["objects"]))
    return fields


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to an image file")
    args = parser.parse_args()
    print(json.dumps(run(args.image), indent=2))
