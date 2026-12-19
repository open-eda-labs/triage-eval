import json
import re
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from triage_eval.cli import app
from triage_eval.context import generation_schema, load_prompt
from triage_eval.contract import recommendation_schema, validate_recommendation
from triage_eval.jsonl import read_jsonl
from triage_eval.llm import Client, Endpoint
from triage_eval.models import Case, RunResult
from triage_eval.queries import QueryRegistry
from triage_eval.run import SCHEMA_VERSION, response_format_payload, run_case, run_set

ROOT = Path(__file__).parent.parent
SET = ROOT / "eval/replay-set/v1"
CASES = read_jsonl(SET / "cases.jsonl", Case)
REG = QueryRegistry.load(ROOT / "queries.yaml")
PROMPT = load_prompt(ROOT / "prompts/triage.v1.md")
CASE = CASES[0]
EV = CASE.evidence[0]
Handler = Callable[[httpx.Request], httpx.Response]


def hyp(evidence: list[dict[str, str]] | None = None) -> dict[str, object]:
    ev = evidence or [{"collector": EV.collector, "query_id": EV.query_id, "value": "ok"}]
    return {"cause": "Dependência lenta", "confidence": "medium", "evidence": ev}


def good(**over: object) -> dict[str, object]:
    doc: dict[str, object] = {
        "hypotheses": [hyp()],
        "not_enough_evidence": False,
        "suggested_action": {"type": "investigate", "text": "Investigar a dependência"},
    }
    return doc | over


def reply(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        },
    )


def ok(doc: dict[str, object]) -> Handler:
    return lambda _: reply(json.dumps(doc))


def client(handler: Handler, log: Path | None = None) -> Client:
    ep = Endpoint("http://x/v1", "m")
    return Client(ep, httpx.MockTransport(handler), log, sleep=lambda _: None)


def run(c: Client, case: Case = CASE, **kw: object) -> RunResult:
    return run_case(
        case,
        c,
        REG,
        PROMPT,
        model="m",
        no_think=False,
        response_format="json_schema",
        **kw,  # type: ignore[arg-type]
    )


def test_schema_version_matches_contract() -> None:
    props = recommendation_schema()["properties"]["versions"]["properties"]
    assert re.search(props["schema"]["pattern"], SCHEMA_VERSION)


def test_valid_output_recommended() -> None:
    r = run(client(ok(good())))
    rec = r.recommendation
    assert rec["status"] == "recommended"
    assert validate_recommendation(rec) == []
    assert rec["trace_id"] == CASE.alert_event["traceparent"].split("-")[1]
    assert rec["event"] == {"source": CASE.alert_event["source"], "id": CASE.alert_event["id"]}
    assert (r.attempts, r.tokens_in, r.tokens_out) == (1, 5, 2)


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```\n{}\n```", "\n```json\n{}```\n"])
def test_single_fence_accepted(fence: str) -> None:
    r = run(client(lambda _: reply(fence.replace("{}", json.dumps(good())))))
    assert r.recommendation["status"] == "recommended"


@pytest.mark.parametrize(
    "wrap",
    [
        "Aqui está: {}",
        "{}\nEspero ter ajudado",
        "```json\n{}\n```\nnota",
        "```json\n{}\n``` ```json\n{}\n```",
    ],
)
def test_text_around_invalid(wrap: str) -> None:
    r = run(client(lambda _: reply(wrap.replace("{}", json.dumps(good())))))
    rec = r.recommendation
    assert rec["status"] == "failed"
    assert rec["failure_reason"] == "output_invalid"
    assert validate_recommendation(rec) == []


def test_evidence_outside_case_or_registry() -> None:
    in_case = {(e.collector, e.query_id) for e in CASE.evidence}
    other = next(q for r in REG.rules() for q in REG.queries_for(r) if q not in in_case)
    for coll, qid in [other, ("inventado", "nada")]:
        h = hyp([{"collector": coll, "query_id": qid, "value": "x"}])
        r = run(client(ok(good(hypotheses=[h]))))
        assert r.recommendation["failure_reason"] == "output_invalid"


def test_evidence_in_case_but_not_in_registry() -> None:
    case = CASE.model_copy(
        update={"evidence": [EV.model_copy(update={"query_id": "fora-do-registro"})]}
    )
    h = hyp([{"collector": EV.collector, "query_id": "fora-do-registro", "value": "x"}])
    r = run(client(ok(good(hypotheses=[h]))), case)
    assert r.recommendation["failure_reason"] == "output_invalid"


def test_contract_failure_is_output_invalid() -> None:
    bad = good(suggested_action={"type": "investigate", "text": "veja http://x.io/a"})
    r = run(client(ok(bad)))
    assert r.recommendation["failure_reason"] == "output_invalid"
    assert validate_recommendation(r.recommendation) == []


def test_extra_keys_invalid() -> None:
    r = run(client(ok(good() | {"status": "failed"})))
    assert r.recommendation["failure_reason"] == "output_invalid"


@pytest.mark.parametrize("reason", ["timeout", "model_error"])
def test_llm_errors_fail_and_continue(reason: str, tmp_path: Path) -> None:
    def h(_: httpx.Request) -> httpx.Response:
        if reason == "timeout":
            raise httpx.ReadTimeout("t")
        return httpx.Response(500)

    with client(h) as c:
        res = run_set(
            CASES[:2], tmp_path, c, REG, PROMPT,
            model="m", no_think=False, response_format="none", set_version="v1",
        )  # fmt: skip
    assert len(res) == 2
    for r in res:
        rec = r.recommendation
        assert rec["status"] == "failed"
        assert rec["failure_reason"] == reason
        assert rec["hypotheses"] == []
        assert rec["suggested_action"]["type"] == "escalate"
        assert validate_recommendation(rec) == []
        assert r.attempts == 3


def test_latency_adds_assembly_time() -> None:
    ticks = iter([10.0, 10.5])
    r = run(client(ok(good())), clock=lambda: next(ticks))
    # latência do Client (relógio real, ~0) mais 0,5 s de montagem
    assert 0.5 <= r.latency_s < 1.5


def test_resume_does_not_duplicate(tmp_path: Path) -> None:
    n = {"c": 0}

    def h(_: httpx.Request) -> httpx.Response:
        n["c"] += 1
        return reply(json.dumps(good()))

    with client(h, tmp_path / "requests.jsonl") as c:
        for cases in (CASES[:2], CASES[:3]):
            res = run_set(
                cases, tmp_path, c, REG, PROMPT,
                model="m", no_think=False, response_format="none", set_version="v1",
            )  # fmt: skip
            assert n["c"] == len(cases)
    ids = [r.case_id for r in read_jsonl(tmp_path / "results.jsonl", RunResult)]
    assert ids == [c.case_id for c in CASES[:3]]
    assert len(res) == 3
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["model"] == "m"
    assert meta["prompt"] == "triage.v2"
    assert meta["set_version"] == "v1"
    assert len((tmp_path / "requests.jsonl").read_text().splitlines()) == 3


def test_response_format_payload() -> None:
    assert response_format_payload("none") is None
    assert response_format_payload("json_object") == {"type": "json_object"}
    p = response_format_payload("json_schema")
    assert p is not None
    assert p["json_schema"]["name"] == "triage"
    assert p["json_schema"]["strict"] is True
    assert p["json_schema"]["schema"] == generation_schema()


def invoke(tmp_path: Path, ids: str) -> tuple[int, str]:
    f = tmp_path / "ids.txt"
    f.write_text(ids)
    args = [
        "run",
        "--set",
        str(SET),
        "--out",
        str(tmp_path / "r"),
        "--base-url",
        "http://127.0.0.1:1/v1",
    ]
    r = CliRunner().invoke(app, [*args, "--model", "m", "--cases", str(f)])
    return r.exit_code, r.output


def test_cli_cases_unknown_id_before_http(tmp_path: Path) -> None:
    code, _ = invoke(tmp_path, f"{CASE.case_id}\nnao-existe\n")
    assert code != 0
    assert not (tmp_path / "r").exists()


def test_cli_cases_restricts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import triage_eval.cli as cli

    seen: list[str] = []
    monkeypatch.setattr(
        cli, "run_set", lambda cases, *a, **k: seen.extend(c.case_id for c in cases)
    )
    code, out = invoke(tmp_path, f"{CASES[3].case_id}\n\n{CASES[1].case_id}\n")
    assert code == 0, out
    assert seen == [CASES[1].case_id, CASES[3].case_id]


def _kw() -> dict[str, object]:
    return {"model": "m", "no_think": False, "response_format": "none", "set_version": "v1"}


def test_resume_truncated_last_line(tmp_path: Path) -> None:
    with client(ok(good())) as c:
        run_set(CASES[:3], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    path = tmp_path / "results.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + lines[1] + lines[2][:40])
    with client(ok(good())) as c:
        res = run_set(CASES[:3], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    ids = [r.case_id for r in read_jsonl(path, RunResult)]
    assert ids == [c.case_id for c in CASES[:3]]
    assert len(res) == 3


def test_resume_missing_trailing_newline(tmp_path: Path) -> None:
    with client(ok(good())) as c:
        run_set(CASES[:2], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    path = tmp_path / "results.jsonl"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    with client(ok(good())) as c:
        run_set(CASES[:3], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    assert len(read_jsonl(path, RunResult)) == 3


def test_resume_corrupt_middle_line_raises(tmp_path: Path) -> None:
    with client(ok(good())) as c:
        run_set(CASES[:3], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    path = tmp_path / "results.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b"{lixo\n" + lines[2])
    with client(ok(good())) as c, pytest.raises(ValueError, match="linha 2"):
        run_set(CASES[:3], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]


def test_resume_meta_mismatch_raises(tmp_path: Path) -> None:
    with client(ok(good())) as c:
        run_set(CASES[:1], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
        kw = _kw() | {"model": "outro"}
        with pytest.raises(ValueError, match="model"):
            run_set(CASES[:2], tmp_path, c, REG, PROMPT, **kw)  # type: ignore[arg-type]
        for k, v in (("api_model", "outro"), ("set_version", "v9")):
            with pytest.raises(ValueError, match=k):
                run_set(CASES[:2], tmp_path, c, REG, PROMPT, **(_kw() | {k: v}))  # type: ignore[arg-type]


def test_resume_with_other_timeout_is_recorded(tmp_path: Path) -> None:
    with client(ok(good())) as c:
        run_set(CASES[:1], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
        run_set(CASES[:2], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
        assert "resumes" not in json.loads((tmp_path / "meta.json").read_text())
        for t, n in ((600.0, 5), (600.0, 5), (900.0, 7), (900.0, 7)):
            kw = _kw() | {"timeout_s": t, "max_attempts": n}
            run_set(CASES[:3], tmp_path, c, REG, PROMPT, **kw)  # type: ignore[arg-type]
    text = (tmp_path / "meta.json").read_text()
    assert text == json.dumps(json.loads(text), sort_keys=True) + "\n"
    meta = json.loads(text)
    assert (meta["timeout_s"], meta["max_attempts"]) == (180.0, 3)
    assert [(r["done"], r["timeout_s"], r["max_attempts"]) for r in meta["resumes"]] == [
        (2, 600.0, 5),
        (3, 900.0, 7),
    ]


def test_deeply_nested_reply_is_output_invalid() -> None:
    r = run(client(lambda _: reply("[" * 100000)))
    assert r.recommendation["failure_reason"] == "output_invalid"


def test_cli_api_model_sent_logical_name_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import triage_eval.cli as cli

    bodies: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return reply(json.dumps(good()))

    monkeypatch.setattr(
        cli,
        "Client",
        lambda ep, request_log=None: Client(ep, httpx.MockTransport(handler), request_log),
    )
    f = tmp_path / "ids.txt"
    f.write_text(CASE.case_id)
    out = tmp_path / "r"
    r = CliRunner().invoke(
        app,
        [
            *("run", "--set", str(SET), "--out", str(out), "--base-url", "http://x/v1"),
            *("--model", "gemma-3-12b", "--api-model", "org/x", "--cases", str(f)),
            *("--response-format", "none"),
        ],
    )
    assert r.exit_code == 0, r.output
    assert bodies[0]["model"] == "org/x"
    res = read_jsonl(out / "results.jsonl", RunResult)[0]
    assert res.recommendation["versions"]["model"] == "gemma-3-12b"
    assert res.recommendation["status"] == "recommended"
    assert json.loads((out / "meta.json").read_text())["model"] == "gemma-3-12b"


def test_cli_timeout_attempts_recorded_and_run_value_error_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import triage_eval.cli as cli

    eps: list[Endpoint] = []

    def mk(ep: Endpoint, request_log: Path | None = None) -> Client:
        eps.append(ep)
        return Client(ep, httpx.MockTransport(ok(good())), request_log)

    monkeypatch.setattr(cli, "Client", mk)
    f = tmp_path / "ids.txt"
    f.write_text(CASE.case_id)
    out = tmp_path / "r"
    args = [
        *("run", "--set", str(SET), "--out", str(out), "--base-url", "http://x/v1"),
        *("--cases", str(f), "--response-format", "none"),
        *("--timeout", "42", "--max-attempts", "2"),
    ]
    assert CliRunner().invoke(app, [*args, "--model", "m", "--api-model", "org/m"]).exit_code == 0
    assert (eps[0].timeout_s, eps[0].max_attempts) == (42.0, 2)
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["timeout_s"], meta["max_attempts"]) == (42.0, 2)
    assert (meta["api_model"], meta["set_version"]) == ("org/m", "v1")
    res = CliRunner().invoke(app, [*args, "--model", "outro"])
    assert res.exit_code == 2
    assert "retomada incompatível" in res.output


def test_failed_output_is_not_enough_evidence_false() -> None:
    r = run(client(lambda _: reply("lixo")))
    assert r.recommendation["not_enough_evidence"] is False
    assert r.recommendation["status"] == "failed"


def test_list_with_model_keys_is_output_invalid() -> None:
    r = run(
        client(
            lambda _: reply(
                json.dumps(sorted(["hypotheses", "not_enough_evidence", "suggested_action"]))
            )
        )
    )
    assert r.recommendation["failure_reason"] == "output_invalid"


def test_latency_adds_assembly_time_when_llm_fails() -> None:
    ticks = iter([10.0, 10.5])
    r = run(client(lambda _: httpx.Response(400, text="x")), clock=lambda: next(ticks))
    assert r.recommendation["failure_reason"] == "model_error"
    assert 0.5 <= r.latency_s < 1.5


def test_resume_when_only_line_is_truncated(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"case_id": "x"')
    with client(ok(good())) as c:
        res = run_set(CASES[:2], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    assert len(res) == 2
    assert [r.case_id for r in read_jsonl(path, RunResult)] == [c.case_id for c in CASES[:2]]


def test_load_done_completes_missing_newline(tmp_path: Path) -> None:
    with client(ok(good())) as c:
        run_set(CASES[:2], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    path = tmp_path / "results.jsonl"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    from triage_eval.run import _load_done

    assert len(_load_done(path, RunResult)) == 2
    assert path.read_bytes().endswith(b"\n")
    assert len(path.read_bytes().splitlines()) == 2


def test_run_set_creates_nested_out_dir_and_meta_is_sorted(tmp_path: Path) -> None:
    out = tmp_path / "a" / "b"
    with client(ok(good())) as c:
        run_set(CASES[:1], out, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    for name in ("meta.json", "canary.json"):
        text = (out / name).read_text(encoding="utf-8")
        assert text == json.dumps(json.loads(text), sort_keys=True) + "\n"
    assert json.loads((out / "meta.json").read_text())["api_model"] == "m"
    assert (out / "canary.json").read_text() == '{"findings": 0}\n'


@pytest.mark.parametrize("hyps", [5, "x", {}, [5], [{"cause": "x"}], [{"evidence": 5}]])
def test_malformed_hypotheses_are_output_invalid(hyps: object) -> None:
    r = run(client(ok(good(hypotheses=hyps))))
    assert r.recommendation["failure_reason"] == "output_invalid"


def test_load_done_does_not_open_for_writing_when_nothing_to_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triage_eval.run import _load_done

    with client(ok(good())) as c:
        run_set(CASES[:2], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    modes: list[str] = []
    real = Path.open

    def spy(self: Path, mode: str = "r", *a: object, **k: object) -> object:
        modes.append(mode)
        return real(self, mode, *a, **k)  # type: ignore[call-overload]

    monkeypatch.setattr(Path, "open", spy)
    assert len(_load_done(tmp_path / "results.jsonl", RunResult)) == 2
    assert "r+b" not in modes


def test_load_done_only_adds_the_one_missing_newline(tmp_path: Path) -> None:
    from triage_eval.run import _load_done

    with client(ok(good())) as c:
        run_set(CASES[:3], tmp_path, c, REG, PROMPT, **_kw())  # type: ignore[arg-type]
    path = tmp_path / "results.jsonl"
    complete = path.read_bytes()
    path.write_bytes(complete.rstrip(b"\n"))
    assert len(_load_done(path, RunResult)) == 3
    assert path.read_bytes() == complete
    assert len(_load_done(path, RunResult)) == 3
    assert path.read_bytes() == complete


def test_no_runbook_run_is_v1_and_resume_cannot_mix(tmp_path: Path) -> None:
    with client(lambda _: reply(json.dumps(good())), tmp_path / "requests.jsonl") as c:
        res = run_set(
            CASES[:1], tmp_path, c, REG, PROMPT,
            model="m", no_think=False, response_format="none", set_version="v1", runbook=False,
        )  # fmt: skip
        assert res[0].recommendation["versions"]["prompt"] == "triage.v1"
        with pytest.raises(ValueError, match="prompt"):
            run_set(
                CASES[:2], tmp_path, c, REG, PROMPT,
                model="m", no_think=False, response_format="none", set_version="v1",
            )  # fmt: skip
    assert json.loads((tmp_path / "meta.json").read_text())["prompt"] == "triage.v1"
