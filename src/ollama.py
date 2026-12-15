"""Talks to Ollama. This is the only file in the project that opens a network connection."""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlsplit


class ModelError(Exception):
    """Ollama could not answer."""


class PromptTooLong(ModelError):
    """The prompt does not fit in the model's context."""


class NotPrivate(Exception):
    """Continuing would send notes off this machine."""


@dataclass
class Reply:
    message: dict
    prompt_tokens: int
    output_tokens: int

    @property
    def text(self) -> str:
        return (self.message.get("content") or "").strip()

    @property
    def tool_calls(self) -> list[dict]:
        return self.message.get("tool_calls") or []


def require_loopback(url: str) -> None:
    host = urlsplit(url).hostname or ""
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if not local:
        raise NotPrivate(
            f"{url} is not on this machine, so your notes would be sent over the network. "
            "Use a 127.0.0.1 address."
        )


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass
class Ollama:
    model: str
    url: str = "http://127.0.0.1:11434"
    context: int = 65536
    timeout: int = 1800
    # ProxyHandler({}) ignores http_proxy settings, which would otherwise carry notes elsewhere.
    _opener: urllib.request.OpenerDirector = field(
        default_factory=lambda: urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirects
        ),
        repr=False,
    )

    def __post_init__(self):
        require_loopback(self.url)

    def check_model(self) -> None:
        """Ollama can forward some models to its cloud, so make sure this one runs here."""
        info = self._post("/api/show", {"model": self.model})
        tag = self.model.rpartition(":")[2]
        if info.get("remote_host") or info.get("remote_model") or tag.endswith("cloud"):
            raise NotPrivate(f"{self.model} runs in Ollama's cloud, not on this machine.")
        if "tools" not in info.get("capabilities", ["tools"]):
            raise ModelError(f"{self.model} can't use tools. Try gpt-oss:20b.")

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        schema: dict | None = None,
        effort: str | bool = "medium",
        max_tokens: int = 8000,
        temperature: float | None = None,
    ) -> Reply:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": effort,
            # Without these, Ollama silently drops the oldest text when a prompt is too long.
            "truncate": False,
            "shift": False,
            "options": {"num_ctx": self.context, "num_predict": max_tokens},
        }
        if temperature is not None:
            body["options"]["temperature"] = temperature
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        data = self._post("/api/chat", body)
        return Reply(data["message"], data.get("prompt_eval_count", 0), data.get("eval_count", 0))

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(
            self.url.rstrip("/") + path,
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if "context length" in detail:
                raise PromptTooLong(detail) from error
            if error.code == 404 and "not found" in detail:
                raise ModelError(
                    f"{self.model} isn't installed. Run: ollama pull {self.model}"
                ) from error
            raise ModelError(f"Ollama returned an error ({error.code}): {detail[:300]}") from error
        except (urllib.error.URLError, OSError) as error:
            raise ModelError(f"Can't reach Ollama at {self.url}. Is it running? ({error})") from error
