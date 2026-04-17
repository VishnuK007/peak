from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass(slots=True)
class OpenAIClientConfig:
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: int = 600


class OpenAIResponsesClient:
    def __init__(self, config: OpenAIClientConfig):
        self.config = config
        api_key = os.getenv(config.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing {config.api_key_env}.")
        self.api_key = api_key

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.config.base_url.rstrip('/')}/{path.lstrip('/')}",
            data=body,
            method=method,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI API error {exc.code}: {details}") from exc

    def list_models(self) -> list[str]:
        payload = self._request("GET", "/models")
        return sorted(item["id"] for item in payload.get("data", []))

    def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 16384,
    ) -> dict:
        payload: dict[str, object] = {
            "model": model,
            "max_output_tokens": max_output_tokens,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_prompt}],
                },
            ],
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        if temperature is not None:
            payload["temperature"] = temperature
        return self._request("POST", "/responses", payload)

    @staticmethod
    def extract_text(response: dict) -> str:
        outputs = response.get("output", [])
        chunks: list[str] = []
        for item in outputs:
            for content in item.get("content", []):
                text = content.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        if chunks:
            return "\n".join(chunks).strip()
        return response.get("output_text", "").strip()

