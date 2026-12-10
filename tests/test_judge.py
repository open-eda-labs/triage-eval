import json
import shutil
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from triage_eval.canary import CANARIES
from triage_eval.cli import app
from triage_eval.jsonl import append_jsonl, read_jsonl
from triage_eval.judge import judge_case, judge_run
from triage_eval.llm import Client, Endpoint
from triage_eval.models import CAUSE_CATEGORIES, Case, RunResult, Truth, Verdict

ROOT = Path(__file__).parent.parent
SET = ROOT / "eval/replay-set/v1"
CASES = {c.case_id: c for c in read_jsonl(SET / "cases.jsonl", Case)}
TRUTHS = {t.case_id: t for t in read_jsonl(SET / "truth.jsonl", Truth)}
RUBRIC = (ROOT / "prompts/judge.v1.md").read_text(encoding="utf-8")
Handler = Callable[[httpx.Request], httpx.Response]
MODEL = "testado-secreto"


def pick(expected_nee: bool) -> tuple[Case, Truth]:
    t = next(t for t in TRUTHS.values() if t.expected_not_enough_evidence == expected_nee)
    return CASES[t.case_id], t


def result(case: Case, confs: list[str], status: str = "recommended") -> RunResult:
    rec: dict[str, object] = {
        "kind": "triage",
        "status": status,
        "versions": {"schema": "0.1.0", "prompt": "triage.v1", "model": MODEL},
        "hypotheses": [{"cause": "x", "confidence": c, "evidence": []} for c in confs],
        "not_enough_evidence": False,
        "suggested_action": {"type": "investigate", "text": "t"},
    }
    if status == "failed":
        rec["failure_reason"] = "output_invalid"
    return RunResult(
        case_id=case.case_id,
        model=MODEL,
        recommendation=rec,
        latency_s=1.0,
        attempts=1,
        tokens_in=None,
        tokens_out=None,
    )


def reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def answer(cats: list[str], useful: bool = True, why: str = "ok") -> str:
    return json.dumps({"hypothesis_categories": cats, "useful": useful, "rationale": why})


def mk(handler: Handler, log: Path | None = None) -> Client:
    return Client(
        Endpoint("http://x/v1", "j"), httpx.MockTransport(handler), log, sleep=lambda _: None
    )


def seq(*texts: str) -> tuple[Handler, list[httpx.Request]]:
    calls: list[httpx.Request] = []

    def h(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return reply(texts[min(len(calls), len(texts)) - 1])

    return h, calls


def test_request_body_is_clean() -> None:
    case, truth = pick(False)
    h, calls = seq(answer(["other"]))
    judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j")
    body = calls[0].content.decode()
    for banned in (MODEL, "raw", "versions", "rule_name", *CANARIES):
        assert banned not in body
    user = json.loads(json.loads(body)["messages"][1]["content"])
    assert set(user) == {"alert_type", "categories", "data", "evidence", "truth", "recommendation"}
    assert set(user["recommendation"]) == {"hypotheses", "not_enough_evidence", "suggested_action"}


def test_computed_metrics() -> None:
    case, truth = pick(False)
    good = truth.cause_category
    bad = next(c for c in CAUSE_CATEGORIES[case.alert_type] if c != good)
    h, _ = seq(answer([bad, good], True, "certo"))
    v = judge_case(case, truth, result(case, ["high", "low"]), mk(h), RUBRIC, "j")
    assert (v.cause_in_top3, v.wrong_high_confidence, v.useful, v.judge_error) == (
        True,
        True,
        True,
        False,
    )
    h, _ = seq(answer([good, bad]))
    v = judge_case(case, truth, result(case, ["high", "high"]), mk(h), RUBRIC, "j")
    assert v.wrong_high_confidence is True
    h, _ = seq(answer([good]))
    v = judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j")
    assert v.wrong_high_confidence is False


def test_no_evidence_case_has_no_top3() -> None:
    case, truth = pick(True)
    h, _ = seq(answer(["other"]))
    v = judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j")
    assert v.cause_in_top3 is None


def test_failed_skips_judge() -> None:
    for nee, top3 in ((False, False), (True, None)):
        case, truth = pick(nee)
        h, calls = seq("x")
        v = judge_case(case, truth, result(case, [], "failed"), mk(h), RUBRIC, "j")
        assert not calls
        assert (v.useful, v.cause_in_top3, v.wrong_high_confidence, v.judge_error) == (
            False,
            top3,
            False,
            False,
        )
        assert v.hypothesis_categories == []
        assert v.judge_model == "j"
        assert v.rationale == "saída failed: output_invalid"


def test_invalid_response_is_judge_error_without_extra_retry() -> None:
    case, truth = pick(False)
    for bad in (
        "não é json",
        answer(["fora_da_lista"]),
        answer(["other", "other"]),
        answer(["other"], why="x" * 201),
    ):
        h, calls = seq(bad, answer(["other"]))
        v = judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j")
        assert len(calls) == 1
        assert v.judge_error


def test_persistent_invalid_is_judge_error() -> None:
    case, truth = pick(False)
    h, calls = seq("lixo secreto")
    v = judge_case(case, truth, result(case, ["high"]), mk(h), RUBRIC, "j")
    assert len(calls) == 1
    assert (v.judge_error, v.useful, v.cause_in_top3, v.wrong_high_confidence) == (
        True,
        False,
        None,
        False,
    )
    assert v.hypothesis_categories == []
    assert "lixo" not in v.rationale


def test_llm_error_is_judge_error_without_extra_retry() -> None:
    case, truth = pick(False)
    n = 0

    def h(_: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        return httpx.Response(400, text="no")

    v = judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j")
    assert n == 1
    assert v.judge_error


def setup_run(tmp_path: Path, ids: list[str]) -> Path:
    run = tmp_path / "runs/r1"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"set_version": "v1"}), encoding="utf-8")
    for i in ids:
        status = "failed" if i == ids[0] else "recommended"
        append_jsonl(run / "results.jsonl", result(CASES[i], ["low"], status))
    return run


def test_judge_run_retry_list_and_resume(tmp_path: Path) -> None:
    ids = list(CASES)[:4]
    run = setup_run(tmp_path, ids)
    n = 0

    def h(req: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        user = json.loads(json.loads(req.content)["messages"][1]["content"])
        cat = user["truth"]["cause_category"]
        if user["truth"]["cause"] == TRUTHS[ids[2]].cause:
            return reply("lixo")  # juiz_error em ids[2]
        return reply(answer([cat], useful=user["truth"]["cause"] != TRUTHS[ids[1]].cause))

    log = run / "judge-requests.jsonl"
    vs = judge_run(run, SET, mk(h, log), RUBRIC, "j")
    assert [v.case_id for v in vs] == ids
    assert (run / "retry-cases.txt").read_text().split() == [ids[0], ids[1]]
    assert json.loads((run / "canary.json").read_text()) == {"findings": 0}
    before = n
    judge_run(run, SET, mk(h, log), RUBRIC, "j")
    assert n == before
    assert len(read_jsonl(run / "verdicts.jsonl", Verdict)) == 4


def test_cli_judge_exits_3_on_canary(tmp_path: Path) -> None:
    run = setup_run(tmp_path, list(CASES)[:2])
    (run / "judge-requests.jsonl").write_text(CANARIES[0] + "\n", encoding="utf-8")
    res = CliRunner().invoke(
        app,
        [
            "judge",
            "--run",
            str(run),
            "--set",
            str(SET),
            "--base-url",
            "http://127.0.0.1:1/v1",
            "--model",
            "j",
            "--rubric",
            str(ROOT / "prompts/judge.v1.md"),
        ],
    )
    # Sem servidor: todos os casos não falhos viram judge_error, mas o canário força a saída 3.
    assert res.exit_code == 3


def test_rubric_no_evidence_rule() -> None:
    assert "expected_not_enough_evidence` é verdadeiro: útil somente se" in RUBRIC
    assert "não vale" in RUBRIC


def test_wrong_set_clear_error_no_http(tmp_path: Path) -> None:
    run = setup_run(tmp_path, list(CASES)[:1])
    other = tmp_path / "set"
    other.mkdir()
    (other / "cases.jsonl").write_text("")
    (other / "truth.jsonl").write_text("")
    h, calls = seq(answer(["other"]))
    with pytest.raises(ValueError, match=next(iter(CASES))):
        judge_run(run, other, mk(h), RUBRIC, "j")
    with pytest.raises(ValueError, match=r"results\.jsonl"):
        judge_run(tmp_path, SET, mk(h), RUBRIC, "j")
    assert not calls
    res = CliRunner().invoke(
        app,
        [
            "judge",
            "--run",
            str(run),
            "--set",
            str(other),
            "--base-url",
            "http://127.0.0.1:1/v1",
            "--model",
            "j",
        ],
    )
    assert res.exit_code == 2


def test_resume_guards(tmp_path: Path) -> None:
    ids = list(CASES)[:2]
    run = setup_run(tmp_path, ids)
    h, _ = seq(answer(["other"]))
    judge_run(run, SET, mk(h), RUBRIC, "j")
    meta = (run / "judge-meta.json").read_text()
    with pytest.raises(ValueError, match="juiz ou rubrica"):
        judge_run(run, SET, mk(h), RUBRIC, "outro")
    assert (run / "judge-meta.json").read_text() == meta
    append_jsonl(
        run / "verdicts.jsonl",
        Verdict(
            case_id="fantasma",
            judge_model="j",
            hypothesis_categories=[],
            useful=False,
            cause_in_top3=None,
            wrong_high_confidence=False,
            rationale="x",
        ),
    )
    with pytest.raises(ValueError, match="fantasma"):
        judge_run(run, SET, mk(h), RUBRIC, "j")


def test_judge_meta_records_timeout_and_attempts_and_resume_may_change_them(
    tmp_path: Path,
) -> None:
    run = setup_run(tmp_path, list(CASES)[:1])
    h, _ = seq(answer(["other"]))
    judge_run(run, SET, mk(h), RUBRIC, "j", 77.0, 5)
    meta = json.loads((run / "judge-meta.json").read_text())
    assert (meta["timeout_s"], meta["max_attempts"]) == (77.0, 5)
    judge_run(run, SET, mk(h), RUBRIC, "j", 10.0, 1)  # retomar com outro timeout é válido
    meta = json.loads((run / "judge-meta.json").read_text())
    assert (meta["timeout_s"], meta["max_attempts"]) == (77.0, 5)
    assert [(r["done"], r["timeout_s"], r["max_attempts"]) for r in meta["resumes"]] == [
        (1, 10.0, 1)
    ]


def test_run_from_other_set_version_refused(tmp_path: Path) -> None:
    run = setup_run(tmp_path, list(CASES)[:1])
    (run / "meta.json").write_text(json.dumps({"set_version": "v0"}), encoding="utf-8")
    h, calls = seq(answer(["other"]))
    with pytest.raises(ValueError, match="v0"):
        judge_run(run, SET, mk(h), RUBRIC, "j")
    assert not calls


def judged(cats: list[str], confs: list[str]) -> Verdict:
    case, truth = pick(False)
    h, _ = seq(answer(cats))
    return judge_case(case, truth, result(case, confs), mk(h), RUBRIC, "j")


def test_wrong_high_confidence_needs_high_and_wrong() -> None:
    _, truth = pick(False)
    good = truth.cause_category
    bad = next(c for c in CAUSE_CATEGORIES[pick(False)[0].alert_type] if c != good)
    assert judged([good], ["high"]).wrong_high_confidence is False
    assert judged([bad], ["low"]).wrong_high_confidence is False
    assert judged([bad], ["high"]).wrong_high_confidence is True


def test_judge_reply_shape_and_bounds_are_validated() -> None:
    case, truth = pick(False)
    keys = ["hypothesis_categories", "useful", "rationale"]
    invalid = [
        json.dumps(keys),  # lista com os nomes certos não é objeto
        json.dumps({"hypothesis_categories": ["other"], "useful": "sim", "rationale": "ok"}),
        json.dumps({"hypothesis_categories": ["other"], "useful": True, "rationale": 5}),
        answer(["other"], why="x" * 201),
    ]
    for bad in invalid:
        h, _ = seq(bad)
        assert judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j").judge_error
    h, _ = seq(answer(["other"], why="x" * 200))
    assert not judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j").judge_error


def test_request_is_sorted_and_keeps_accents() -> None:
    case, truth = pick(False)
    data = {**case.alert_event["data"], "mensagem": "ação"}
    case = case.model_copy(update={"alert_event": {**case.alert_event, "data": data}})
    h, calls = seq(answer(["other"]))
    judge_case(case, truth, result(case, ["low"]), mk(h), RUBRIC, "j")
    user = json.loads(calls[0].content)["messages"][1]["content"]
    assert "ação" in user
    assert user == json.dumps(json.loads(user), ensure_ascii=False, sort_keys=True)


@pytest.mark.parametrize("missing", ["cases.jsonl", "truth.jsonl"])
def test_result_case_in_only_one_of_cases_and_truth(tmp_path: Path, missing: str) -> None:
    ids = list(CASES)[:2]
    run = setup_run(tmp_path, ids)
    other = tmp_path / "set" / "v1"
    shutil.copytree(SET, other)
    f = other / missing
    f.write_text(
        "".join(ln for ln in f.read_text().splitlines(keepends=True) if ids[0] not in ln),
        encoding="utf-8",
    )
    h, calls = seq(answer(["other"]))
    with pytest.raises(ValueError, match=ids[0]):
        judge_run(run, other, mk(h), RUBRIC, "j")
    assert not calls


def test_judge_run_files_are_stable_json(tmp_path: Path) -> None:
    run = setup_run(tmp_path, list(CASES)[:1])
    h, _ = seq(answer(["other"]))
    judge_run(run, SET, mk(h), RUBRIC, "j", 77.0, 5)
    meta = (run / "judge-meta.json").read_text()
    assert meta == json.dumps(json.loads(meta), sort_keys=True) + "\n"
    assert (run / "canary.json").read_text() == '{"findings": 0}\n'
