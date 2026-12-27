# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Security Architecture

Yttrium is designed for local, single-user workstation execution with explicit defense-in-depth defaults:

- **Loopback-Only Listeners:** The OpenAI gateway (`:8787`), Anthropic gateway (`:8788`), Control & Telemetry API (`:7860`), and internal PolyStrata worker (`:8080`) bind strictly to `127.0.0.1` — never `0.0.0.0`.
- **Encrypted Credential Storage (Windows DPAPI):** Local API keys generated for the OpenAI and Anthropic endpoints are stored encrypted with user-scoped Windows DPAPI (`CryptProtectData` / `CryptUnprotectData`) in `yttrium-endpoints.json` and written atomically via `.tmp` rename. Plaintext keys are never persisted to disk.
- **Constant-Time Authentication & Cross-Key Isolation:** When **Require API Key on 127.0.0.1** is enabled, incoming `Authorization: Bearer`, `x-api-key`, or `api-key` tokens are checked in constant time (`subtle::ConstantTimeEq`). OpenAI and Anthropic keys are isolated per protocol (cross-protocol requests return `HTTP 401`).
- **Control API Origin Protection:** Browser requests to `:7860` carrying foreign `Origin` headers are rejected with `HTTP 403`. Only local loopback (`localhost`, `127.0.0.1`) and Tauri app origins are allowed.
- **Process Containment:** The PolyStrata worker tree (`serve/server.py`, `strata-poly.exe`, `strata-vision.exe`) is attached to a Windows Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so stopping or crashing the host immediately terminates child processes and releases GPU VRAM.
- **Model Download Verification:** The Model Hub verifies remote GGUF v3 headers via a bounded 4 MiB HTTP `Range` request before downloading and checks SHA-256 digests on completed files when provided by Hugging Face.
- **Gateway Response Rewriting Safety:** Custom Model ID overrides rewrite only JSON `"model"`, `"message"."model"`, and `"response"."model"` metadata fields at the gateway boundary — prompt text, tool calls, and assistant message content are never altered.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities.

Instead, report vulnerabilities privately through **GitHub Security Advisories** (`Security` tab -> `Report a vulnerability` on this repository). Please include:

1. A clear description of the issue and potential impact.
2. Steps or a minimal proof-of-concept to reproduce it.
3. Your Yttrium version, PolyStrata runtime tag, and Windows version.

We aim to acknowledge reports within 72 hours and coordinate a fix and advisory before public disclosure.

## Operational Recommendations

- Enable **Require API Key on 127.0.0.1** in the **API Gateway** view whenever running untrusted local browser extensions or web apps alongside Yttrium.
- Never commit `yttrium-endpoints.json`, `api_keys.json`, `.env*`, or personal model paths/logs to public repositories.
- Do not expose ports `:8787`, `:8788`, `:7860`, or `:8080` directly to the public internet without an authenticated reverse proxy and TLS.
