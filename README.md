# Topic 15 — Implement Gemini Models in Code

Five small Python examples using Google's `google-genai` SDK. All live requests use
`GEMINI_API_KEY` from the process environment or the ignored local `.env` file.
No key is included in source, traces, tests, or version control.

## Setup

Requires Python 3.10+.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`.env` is present with an empty `GEMINI_API_KEY` value; add your key there. The
same settings are documented in `.env.example`. Do not commit `.env`.

## Run each task

Run commands from this project folder with the virtual environment activated:

```powershell
python sdk_setup.py
python function_tools.py
python response_schema.py
python multimodal.py C:\path\to\your-image.jpg
python safety_settings.py
pytest -q
```

The multimodal example accepts a local image up to 10 MiB. Each script makes a
real Gemini request and therefore needs a valid API key and network access. The
safety script uses a benign example; whether a particular live prompt is blocked
depends on the service's safety decision. Its safety-block path is tested with a
deterministic mocked response.

## Safeguards and evidence

Shared request handling in `gemini_common.py` enforces a configurable estimated
input-token budget, sets a per-request SDK timeout, retries transient failures
with capped exponential backoff, and writes JSON Lines traces to `traces/`.
Function execution is limited to five model hops. JSON outputs are parsed and
schema-validated before returning. Invalid outputs are quarantined as errors;
safety blocks return an explicit `blocked` status.

The checked-in JSON files under `traces/` are **offline-test fixtures**, not
claims of live API calls. Live runs append runtime traces to corresponding
`.jsonl` files. Tests mock the SDK, so no key is needed to verify behavior.

## Test evidence

Run `pytest -q` for offline success and failure tests covering SDK configuration,
missing credentials, tool execution and unknown tools, hop limits, schema
validation, multimodal field validation, safety blocks, timeout/retry behavior,
token-budget rejection, and response quarantine.

```text
10 passed in 2.77s
```

Captured offline test output; elapsed time varies by machine.

## Reflection

I organized the assessment around five small runnable scripts and one shared
module, rather than building a general-purpose agent framework. The shared
request function keeps timeout configuration, transient-error retries,
estimated input-budget enforcement, and structured traces consistent across
the examples. API credentials are loaded only from environment variables or
the ignored local `.env` file. The checked-in `.env` intentionally contains an
empty key so the project is ready for local configuration without exposing a
secret.

The function-calling example uses a real Gemini function declaration and
executes returned `word_count` calls before asking the model to continue. Its
five-hop cap prevents an unbounded tool loop. The schema and image examples
validate JSON locally after requesting schema-constrained output; this second
validation step means malformed model output is never accepted just because
the API was asked for JSON. The safety example checks candidate finish reasons
and returns a clear blocked status instead of treating a filter decision as a
successful text response.

Tests use fake SDK responses so the important success and failure paths can run
without network access or an API key. Trace fixtures are labeled as offline
examples; actual calls append JSONL records. A limitation is that the local
token count is an estimate, not the provider's final token accounting, and
service safety behavior may vary by prompt and model. Given more time, I would
add optional live smoke tests, report provider usage metadata when available,
and record measured latency and token counts from real requests. The current
design favors a small auditable assessment project and safe failure behavior
over additional features outside the rubric.

Offline measurements are ten tests passed, zero live requests, and zero API
cost; this verifies local behavior, not model latency. The timeout uses
milliseconds; retries cap at four seconds, separately from the five-hop tool
limit on function execution and loop behavior.

## Security check

The repository includes `.env.example` with a blank key and `.gitignore`
excludes `.env`. Confirm locally before publishing:

```powershell
Select-String -Path *.py,tests\*.py,traces\* -Pattern 'AIza[0-9A-Za-z_-]{30,}'
```

No output means no Google API key pattern was found in those files.
