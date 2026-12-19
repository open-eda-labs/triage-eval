"""Cliente mínimo da API compatível com OpenAI (Ollama, NIM, LiteLLM)."""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 180.0
    max_attempts: int = 3

    @classmethod
    def from_env(
        cls, base_url: str, model: str, timeout_s: float = 180.0, max_attempts: int = 3
    ) -> "Endpoint":
        return cls(
            base_url=base_url,
            model=model,
            api_key=os.environ.get("TRIAGE_EVAL_API_KEY") or None,
            timeout_s=timeout_s,
            max_attempts=max_attempts,
        )


Kind = Literal["model_error", "timeout"]


@dataclass(frozen=True)
class ChatResult:
    text: str
    tokens_in: int | None
    tokens_out: int | None
    attempts: int
    latency_s: float


class LLMError(Exception):
    def __init__(
        self,
        message: str,
        kind: Kind,
        attempts: int,
        latency_s: float,
    ):
        super().__init__(message)
        self.kind = kind
        self.attempts = attempts
        self.latency_s = latency_s


def _int_or_none(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


class Client:
    def __init__(
        self,
        endpoint: Endpoint,
        transport: httpx.BaseTransport | None = None,
        request_log: Path | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._ep = endpoint
        self._http = httpx.Client(transport=transport, timeout=endpoint.timeout_s)
        self._log = request_log
        self._clock = clock
        self._sleep = sleep

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def _snippet(self, resp: httpx.Response) -> str:
        text = resp.text
        key = self._ep.api_key
        if key:
            text = text.replace(key, "***")
        return text[:200]

    def _log_request(self, body: dict[str, Any]) -> None:
        if self._log is None:
            return
        with self._log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(body, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _attempt(
        self, url: str, body: dict[str, Any], headers: dict[str, str], attempts: int, start: float
    ) -> ChatResult | tuple[Kind, str]:
        """Uma tentativa: o resultado, ou (tipo, motivo) se vale repetir; erro fatal levanta."""
        try:
            resp = self._http.post(url, json=body, headers=headers)
        except httpx.TimeoutException:
            return "timeout", "tempo esgotado na requisição"
        except httpx.TransportError as e:
            return "model_error", f"falha de transporte: {type(e).__name__}"
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            msg = f"erro de HTTP não repetível: {type(e).__name__}"
            raise LLMError(msg, "model_error", attempts, self._clock() - start) from None
        if resp.status_code == 429 or resp.status_code >= 500:
            return "model_error", f"HTTP {resp.status_code}: {self._snippet(resp)}"
        if resp.status_code >= 400:
            msg = f"HTTP {resp.status_code}: {self._snippet(resp)}"
            raise LLMError(msg, "model_error", attempts, self._clock() - start)
        return self._parse(resp, attempts, self._clock() - start)

    def chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None,
        *,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        body: dict[str, Any] = {"model": self._ep.model, "messages": messages, "temperature": 0}
        if response_format is not None:
            body["response_format"] = response_format
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self._ep.api_key is not None:
            headers["Authorization"] = f"Bearer {self._ep.api_key}"
        url = self._ep.base_url.rstrip("/") + "/chat/completions"

        start = self._clock()
        failure: tuple[Kind, str] = ("model_error", "sem tentativas")
        attempts = 0
        while attempts < self._ep.max_attempts:
            if attempts:
                self._sleep(0.5 * 2 ** (attempts - 1))
            attempts += 1
            self._log_request(body)
            outcome = self._attempt(url, body, headers, attempts, start)
            if isinstance(outcome, ChatResult):
                return outcome
            failure = outcome
        kind, last = failure
        msg = f"falhou após {attempts} tentativas: {last}"
        raise LLMError(msg, kind, attempts, self._clock() - start)

    @staticmethod
    def _parse(resp: httpx.Response, attempts: int, latency_s: float) -> ChatResult:
        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(
                "resposta do modelo com formato inválido", "model_error", attempts, latency_s
            ) from e
        if not isinstance(text, str):
            raise LLMError("resposta do modelo sem texto", "model_error", attempts, latency_s)
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return ChatResult(
            text=text,
            tokens_in=_int_or_none(usage.get("prompt_tokens")),
            tokens_out=_int_or_none(usage.get("completion_tokens")),
            attempts=attempts,
            latency_s=latency_s,
        )
