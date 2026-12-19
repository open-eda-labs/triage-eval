import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from triage_eval.llm import Client, Endpoint, LLMError

MSGS = [{"role": "user", "content": "oi"}]
OK = {
    "choices": [{"message": {"content": "olá"}}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}
KEY = "segredo-xyz"


def make(
    handler: Callable[[httpx.Request], httpx.Response],
    tmp_path: Path,
    key: str | None = KEY,
    clock: Callable[[], float] | None = None,
) -> tuple[Client, list[float], Path]:
    sleeps: list[float] = []
    log = tmp_path / "req.jsonl"
    ep = Endpoint("http://x/v1/", "m", key)
    kw = {"clock": clock} if clock else {}
    c = Client(ep, httpx.MockTransport(handler), log, sleep=sleeps.append, **kw)
    return c, sleeps, log


def test_sucesso(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def h(r: httpx.Request) -> httpx.Response:
        seen.append(r)
        return httpx.Response(200, json=OK)

    c, _, log = make(h, tmp_path)
    r = c.chat(MSGS, {"type": "json_object"})
    assert (r.text, r.tokens_in, r.tokens_out, r.attempts) == ("olá", 7, 3, 1)
    assert str(seen[0].url) == "http://x/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(seen[0].content)
    assert body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert KEY not in log.read_text()


def test_sem_chave_sem_cabecalho_e_sem_uso(tmp_path: Path) -> None:
    def h(r: httpx.Request) -> httpx.Response:
        assert "authorization" not in r.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}]})

    c, _, _ = make(h, tmp_path, key=None)
    r = c.chat(MSGS, None)
    assert (r.tokens_in, r.tokens_out) == (None, None)


def test_429_e_503_depois_200(tmp_path: Path) -> None:
    codes = iter([429, 503, 200])

    def h(r: httpx.Request) -> httpx.Response:
        code = next(codes)
        return httpx.Response(code, json=OK if code == 200 else {})

    c, sleeps, log = make(h, tmp_path)
    assert c.chat(MSGS, None).attempts == 3
    assert sleeps == [0.5, 1.0]
    assert len(log.read_text().splitlines()) == 3


def test_500_esgota(tmp_path: Path) -> None:
    c, _, _ = make(lambda r: httpx.Response(500, text="boom"), tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert ei.value.kind == "model_error"
    assert ei.value.attempts == 3
    assert KEY not in str(ei.value)
    assert ei.value.attempts == 3
    assert ei.value.latency_s >= 0


def test_timeout_repetido(tmp_path: Path) -> None:
    def h(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("t", request=r)

    c, _, _ = make(h, tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert ei.value.kind == "timeout"
    assert ei.value.attempts == 3
    assert ei.value.latency_s >= 0


def test_transporte_vira_model_error(tmp_path: Path) -> None:
    def h(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("x", request=r)

    c, _, _ = make(h, tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert ei.value.kind == "model_error"


def test_400_nao_repete(tmp_path: Path) -> None:
    c, sleeps, log = make(lambda r: httpx.Response(400, text="ruim " * 100), tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert (ei.value.kind, ei.value.attempts) == ("model_error", 1)
    assert "400" in str(ei.value)
    assert len(str(ei.value)) < 300
    assert sleeps == []
    assert len(log.read_text().splitlines()) == 1


def test_formato_invalido(tmp_path: Path) -> None:
    c, _, _ = make(lambda r: httpx.Response(200, json={"choices": []}), tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert ei.value.kind == "model_error"


def test_latencia_cobre_tentativas(tmp_path: Path) -> None:
    ticks = iter([10.0, 25.0])
    codes = iter([503, 200])

    def h(r: httpx.Request) -> httpx.Response:
        code = next(codes)
        return httpx.Response(code, json=OK if code == 200 else {})

    c, _, _ = make(h, tmp_path, clock=lambda: next(ticks))
    assert c.chat(MSGS, None).latency_s == 15.0


def test_chave_fora_do_repr() -> None:
    assert KEY not in repr(Endpoint("http://x", "m", KEY))


def test_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_EVAL_API_KEY", "k")
    assert Endpoint.from_env("http://x", "m").api_key == "k"
    monkeypatch.delenv("TRIAGE_EVAL_API_KEY")
    assert Endpoint.from_env("http://x", "m").api_key is None


def test_chave_no_corpo_401_e_redigida(tmp_path: Path) -> None:
    c, _, log = make(lambda r: httpx.Response(401, text=f"Incorrect API key: {KEY}"), tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert KEY not in str(ei.value)
    assert all(KEY not in str(a) for a in ei.value.args)
    assert KEY not in log.read_text()
    assert "***" in str(ei.value)


def test_chave_no_corpo_5xx_e_redigida(tmp_path: Path) -> None:
    c, _, _ = make(lambda r: httpx.Response(500, text=f"erro {KEY}"), tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert KEY not in str(ei.value)


@pytest.mark.parametrize(
    "exc", [httpx.DecodingError("x"), httpx.TooManyRedirects("x"), httpx.InvalidURL("x")]
)
def test_erro_httpx_nao_repetivel(tmp_path: Path, exc: Exception) -> None:
    def h(r: httpx.Request) -> httpx.Response:
        raise exc

    c, sleeps, _ = make(h, tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert (ei.value.kind, ei.value.attempts) == ("model_error", 1)
    assert type(exc).__name__ in str(ei.value)
    assert sleeps == []


def _seq(tmp_path: Path, steps: list[str]) -> LLMError:
    it = iter(steps)

    def h(r: httpx.Request) -> httpx.Response:
        s = next(it)
        if s == "timeout":
            raise httpx.ReadTimeout("t", request=r)
        return httpx.Response(int(s), json={})

    c, _, _ = make(h, tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    return ei.value


def test_sequencias_mistas(tmp_path: Path) -> None:
    assert _seq(tmp_path, ["503", "503", "timeout"]).kind == "timeout"
    assert _seq(tmp_path, ["timeout", "timeout", "503"]).kind == "model_error"


def test_200_nao_json(tmp_path: Path) -> None:
    c, _, _ = make(lambda r: httpx.Response(200, text="<html>"), tmp_path)
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert ei.value.kind == "model_error"


def test_from_env_vazio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_EVAL_API_KEY", "")
    assert Endpoint.from_env("http://x", "m").api_key is None


def test_context_manager_fecha(tmp_path: Path) -> None:
    c, _, _ = make(lambda r: httpx.Response(200, json=OK), tmp_path)
    with c as cl:
        cl.chat(MSGS, None)
    assert c._http.is_closed


def test_log_line_is_sorted_and_keeps_accents(tmp_path: Path) -> None:
    c, _, log = make(lambda r: httpx.Response(200, json=OK), tmp_path)
    c.chat([{"role": "user", "content": "ação"}], None)
    line = log.read_text(encoding="utf-8")
    assert "ação" in line
    assert line == json.dumps(json.loads(line), ensure_ascii=False, sort_keys=True) + "\n"


@pytest.mark.parametrize("tokens", ["5", True, 1.5, None])
def test_usage_that_is_not_an_int_becomes_none(tmp_path: Path, tokens: object) -> None:
    body = {**OK, "usage": {"prompt_tokens": tokens, "completion_tokens": tokens}}
    c, _, _ = make(lambda r: httpx.Response(200, json=body), tmp_path)
    r = c.chat(MSGS, None)
    assert (r.tokens_in, r.tokens_out) == (None, None)


def _raising(exc: Exception) -> Callable[[httpx.Request], httpx.Response]:
    def h(r: httpx.Request) -> httpx.Response:
        raise exc

    return h


@pytest.mark.parametrize(
    "handler",
    [
        _raising(httpx.DecodingError("x")),  # erro de HTTP não repetível
        lambda r: httpx.Response(400, text="ruim"),  # 4xx
        lambda r: httpx.Response(503, text="ruim"),  # esgota as tentativas
    ],
    ids=["nao-repetivel", "4xx", "esgotado"],
)
def test_error_latency_is_elapsed_time(
    tmp_path: Path, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    ticks = iter([100.0, 100.5])
    c, _, _ = make(handler, tmp_path, clock=lambda: next(ticks))
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, None)
    assert ei.value.latency_s == 0.5
