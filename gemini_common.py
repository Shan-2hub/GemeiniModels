"""Shared configuration, request safeguards, validation, and JSON tracing."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

ROOT = Path(__file__).resolve().parent
TRACE_DIR = ROOT / "traces"


class GeminiAppError(Exception):
    """Expected, user-facing application error."""


class ValidationError(GeminiAppError):
    """Raised when a model response does not meet the application contract."""


class TokenBudgetError(GeminiAppError):
    """Raised before sending a request that exceeds the estimated input budget."""


def settings() -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    return {
        "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "timeout_seconds": positive_int("GEMINI_TIMEOUT_SECONDS", 20),
        "max_retries": positive_int("GEMINI_MAX_RETRIES", 3),
        "max_input_tokens": positive_int("GEMINI_MAX_INPUT_TOKENS", 8000),
    }


def positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise GeminiAppError(f"{name} must be a positive integer") from exc
    if parsed < 1:
        raise GeminiAppError(f"{name} must be a positive integer")
    return parsed


def create_client() -> genai.Client:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiAppError("GEMINI_API_KEY is missing; add it to .env or the environment.")
    return genai.Client(api_key=api_key)


def trace(task: str, event: str, **fields: Any) -> None:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": task,
        "event": event,
        **fields,
    }
    with (TRACE_DIR / f"{task}.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=True, default=str) + "\n")


def estimate_tokens(text: str) -> int:
    """Conservative rough estimate for guardrail purposes, not billing."""
    return (len(text) + 3) // 4


def check_token_budget(text: str, budget: int, task: str, extra_estimated_tokens: int = 0) -> None:
    estimate = estimate_tokens(text) + extra_estimated_tokens
    if estimate > budget:
        trace(task, "budget_rejected", estimated_tokens=estimate, budget=budget)
        raise TokenBudgetError(
            f"Estimated input ({estimate} tokens) exceeds configured budget ({budget})."
        )


def generate(
    client: Any,
    *,
    task: str,
    model: str,
    contents: Any,
    config: dict[str, Any],
    input_text: str,
    max_tokens: int,
    timeout_seconds: int,
    max_retries: int,
    extra_estimated_tokens: int = 0,
    sleep: Any = time.sleep,
) -> Any:
    check_token_budget(input_text, max_tokens, task, extra_estimated_tokens)
    request_config = dict(config)
    request_config["http_options"] = {"timeout": timeout_seconds * 1000}
    for attempt in range(1, max_retries + 1):
        trace(task, "model_call", model=model, attempt=attempt, timeout_seconds=timeout_seconds)
        try:
            response = client.models.generate_content(
                model=model, contents=contents, config=request_config
            )
            trace(task, "model_response", attempt=attempt)
            return response
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()
            if is_timeout:
                trace(task, "timeout", attempt=attempt, error=str(exc))
            transient = is_timeout or isinstance(exc, (ConnectionError, OSError))
            status = getattr(exc, "status_code", getattr(exc, "code", None))
            transient = transient or status == 429 or (isinstance(status, int) and status >= 500)
            if not transient or attempt == max_retries:
                trace(task, "model_error", attempt=attempt, error_type=type(exc).__name__)
                raise
            delay = min(0.5 * (2 ** (attempt - 1)), 4.0)
            trace(task, "retry", attempt=attempt, delay_seconds=delay)
            sleep(delay)
    raise GeminiAppError("Retry loop exited unexpectedly.")


def require_text(response: Any, task: str) -> str:
    try:
        text = getattr(response, "text", None)
    except (AttributeError, ValueError):
        text = None
    if not isinstance(text, str) or not text.strip():
        trace(task, "validation_quarantined", reason="empty_or_missing_text")
        raise ValidationError("Model returned no usable text; response quarantined.")
    return text.strip()


def run_settings() -> dict[str, Any]:
    return settings()
