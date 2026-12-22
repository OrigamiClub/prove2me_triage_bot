"""Minimal structured-output clients for Anthropic and OpenAI (plain HTTP, no SDKs)."""
import json
import time

import requests


class LLMError(RuntimeError):
    pass


def _post(url: str, headers: dict, payload: dict) -> dict:
    for attempt in range(4):
        resp = requests.post(url, headers=headers, json=payload, timeout=180)
        if resp.status_code in (429, 500, 502, 503, 529) and attempt < 3:
            time.sleep(5 * 2**attempt)
            continue
        if resp.status_code >= 400:
            raise LLMError(f"{resp.status_code}: {resp.text[:500]}")
        return resp.json()
    raise LLMError("unreachable")


class LLM:
    def __init__(self, provider: str, model: str, api_key: str | None):
        if not api_key:
            raise LLMError(f"No API key configured for provider {provider!r}")
        self.provider, self.model, self.api_key = provider, model, api_key

    def structured(self, system: str, user: str, schema: dict, name: str = "triage_decision") -> dict:
        if self.provider == "anthropic":
            data = _post(
                "https://api.anthropic.com/v1/messages",
                {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                {
                    "model": self.model,
                    "max_tokens": 4096,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                    "tools": [{"name": name, "description": "Record the triage decision.", "input_schema": schema}],
                    "tool_choice": {"type": "tool", "name": name},
                },
            )
            for block in data.get("content", []):
                if block.get("type") == "tool_use":
                    return block["input"]
            raise LLMError(f"No tool_use block in response: {data}")
        if self.provider == "openai":
            data = _post(
                "https://api.openai.com/v1/chat/completions",
                {"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"},
                {
                    "model": self.model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}},
                },
            )
            return json.loads(data["choices"][0]["message"]["content"])
        raise LLMError(f"Unknown LLM provider {self.provider!r}")
