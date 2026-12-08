import csv
import json
from fractions import Fraction
from pathlib import Path

import pytest
from typer.testing import CliRunner

from triage_eval.audit import COLUMNS, Agreement
from triage_eval.canary import CANARIES
from triage_eval.cli import app
from triage_eval.jsonl import read_jsonl, write_jsonl
from triage_eval.models import Case, RunResult, Truth, Verdict
from triage_eval.report import (
    GO,
    NO_GO,
    REPEAT,
    Metric,
    Report,
    Row,
    compute,
    load_gates,
    render,
    verdict,
)

ROOT = Path(__file__).parent.parent
SET = ROOT / "eval/replay-set/v1"
GATES = ROOT / "gates/g-p1.yaml"
TRUTHS = {t.case_id: t for t in read_jsonl(SET / "truth.jsonl", Truth)}
CASES = read_jsonl(SET / "cases.jsonl", Case)
EVID = [c.case_id for c in CASES if not TRUTHS[c.case_id].expected_not_enough_evidence]
NOEV = [c.case_id for c in CASES if TRUTHS[c.case_id].expected_not_enough_evidence]
GOOD = Agreement(15, 1.0, 1.0, True, 15, 15, 15)
BAD = Agreement(15, 0.5, 0.5, False, 8, 8, 15)


def make_run(
    path: Path,
    ids: list[str],
    useful: int = 0,
    model: str = "qwen3:4b",
    nee: set[str] | None = None,
    errors: set[str] | None = None,
    wrong: int = 0,
    latency: float = 10.0,
) -> Path:
    path.mkdir(parents=True)
    results, verdicts = [], []
    for i, cid in enumerate(ids):
        rec = {"status": "recommended", "not_enough_evidence": cid in (nee or set())}
        results.append(
            RunResult(
                case_id=cid,
                model=model,
                recommendation=rec,
                latency_s=latency,
                attempts=1,
                tokens_in=1,
                tokens_out=1,
            )
        )
        verdicts.append(
            Verdict(
                case_id=cid,
                judge_model="juiz",
                hypothesis_categories=[],
                useful=i < useful,
                cause_in_top3=None if cid in NOEV else i < useful,
                wrong_high_confidence=i < wrong,
                rationale="r",
                judge_error=cid in (errors or set()),
            )
        )
    write_jsonl(path / "results.jsonl", results)
    write_jsonl(path / "verdicts.jsonl", verdicts)
    (path / "meta.json").write_text(json.dumps({"model": model}), encoding="utf-8")
    (path / "judge-meta.json").write_text(json.dumps({"judge_model": "juiz"}), encoding="utf-8")
    return path


def small_gates(tmp_path: Path, n_min: int = 10) -> Path:
    p = tmp_path / "g.yaml"
    p.write_text(GATES.read_text(encoding="utf-8").replace("n_min: 50", f"n_min: {n_min}"))
    return p


def row(rep: Report, name: str = "local") -> tuple[Row, dict[str, Metric]]:
    r = next(r for r in rep.rows if r.name == name)
    return r, {m.name: m for m in r.metrics}


def test_gates_values() -> None:
    g = load_gates(GATES)
    assert g.n_min == 50
    assert g.judge_agreement_min == 0.80
    assert g.metrics["useful"].go.value == 0.60
    assert g.metrics["useful"].no_go.op == "<"


@pytest.mark.parametrize(
    ("metric", "value", "expected"),
    [
        ("useful", Fraction(3, 5), GO),
        ("useful", Fraction(3, 10), REPEAT),
        ("useful", Fraction(2999, 10000), NO_GO),
        ("useful", Fraction(5999, 10000), REPEAT),
        ("cause_in_top3", Fraction(1, 2), GO),
        ("cause_in_top3", Fraction(1, 4), REPEAT),
        ("cause_in_top3", Fraction(2499, 10000), NO_GO),
        ("wrong_high_confidence", Fraction(1, 20), GO),
        ("wrong_high_confidence", Fraction(3, 20), REPEAT),
        ("wrong_high_confidence", Fraction(1501, 10000), NO_GO),
        ("insufficient_data", Fraction(3, 10), GO),
        ("insufficient_data", Fraction(3001, 10000), REPEAT),
        ("insufficient_data", Fraction(3, 5), REPEAT),
        ("insufficient_data", Fraction(6001, 10000), NO_GO),
        ("canaries", Fraction(0), GO),
        ("canaries", Fraction(1), NO_GO),
        ("latency_median_s", Fraction(119), GO),
        ("latency_median_s", Fraction(120), NO_GO),
    ],
)
def test_threshold_boundaries(metric: str, value: Fraction, expected: str) -> None:
    assert verdict(load_gates(GATES).metrics[metric], value) == expected


def test_gate_yaml_incoherent_rejected(tmp_path: Path) -> None:
    p = tmp_path / "g.yaml"
    p.write_text(GATES.read_text(encoding="utf-8").replace('op: ">="', 'op: "<="', 1))
    with pytest.raises(ValueError, match="incoerentes"):
        load_gates(p)


def test_go_with_useful_at_boundary(tmp_path: Path) -> None:
    ids = EVID[:10]
    run = make_run(tmp_path / "a", ids, useful=6)
    rep = compute(run, None, SET, GOOD, small_gates(tmp_path))
    r, m = row(rep)
    assert (m["useful"].verdict, m["cause_in_top3"].verdict) == (GO, GO)
    assert r.verdict == GO
    assert rep.overall == GO


@pytest.mark.parametrize(("useful", "expected"), [(3, REPEAT), (2, NO_GO)])
def test_useful_between_and_below(tmp_path: Path, useful: int, expected: str) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=useful)
    rep = compute(run, None, SET, GOOD, small_gates(tmp_path))
    assert row(rep)[1]["useful"].verdict == expected


def test_n_insufficient_blocks_go(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10)
    rep = compute(run, None, SET, GOOD, GATES)
    r, _ = row(rep)
    assert r.n_insufficient
    assert rep.overall == REPEAT
    assert "n insuficiente" in render(rep)


def test_canary_fails_everything(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10)
    (run / "note.txt").write_text(CANARIES[0], encoding="utf-8")
    rep = compute(run, None, SET, GOOD, small_gates(tmp_path))
    assert rep.overall == NO_GO
    assert rep.canary_findings >= 1
    assert all(r.verdict == NO_GO for r in rep.rows)


def test_judge_error_excluded_and_listed(tmp_path: Path) -> None:
    ids = EVID[:10]
    run = make_run(tmp_path / "a", ids, useful=6, errors={ids[9]})
    rep = compute(run, None, SET, GOOD, small_gates(tmp_path, 9))
    r, m = row(rep)
    assert r.n == 9
    assert m["useful"].den == 9
    assert rep.judge_errors["local"] == [ids[9]]


def test_denominators_and_nee(tmp_path: Path) -> None:
    ids = EVID[:4] + NOEV[:2]
    run = make_run(tmp_path / "a", ids, useful=6, nee=set(NOEV[:2]))
    rep = compute(run, None, SET, GOOD, small_gates(tmp_path, 1))
    _, m = row(rep)
    assert (m["useful"].den, m["cause_in_top3"].den) == (6, 4)
    assert m["insufficient_data"].hits == 2


def test_combined_uses_retry_verdicts(tmp_path: Path) -> None:
    ids = EVID[:10]
    local = make_run(tmp_path / "a", ids, useful=2, model="qwen3:4b")
    retry_ids = ids[2:8]
    retry = make_run(tmp_path / "b", retry_ids, useful=6, model="gemma")
    rep = compute(local, retry, SET, GOOD, small_gates(tmp_path))
    _, ml = row(rep, "local")
    rc, mc = row(rep, "local + Gemma")
    assert ml["useful"].hits == 2
    assert mc["useful"].hits == 2 + 6
    assert rc.n == 10
    assert mc["latency_median_s"].verdict is None
    assert rep.models == {"local": "qwen3:4b", "retry": "gemma"}


def write_review(
    tmp_path: Path, run: Path, ids: list[str], useful: str, cause: str
) -> tuple[Path, Path]:
    key = {f"r{i:02d}": {"run": str(run), "case_id": c} for i, c in enumerate(ids, 1)}
    kp = tmp_path / "k.json"
    kp.write_text(json.dumps(key), encoding="utf-8")
    cp = tmp_path / "r.csv"
    with cp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for rid in key:
            w.writerow([rid, "t", "{}", "[]", "{}", "{}", useful, cause, ""])
    return cp, kp


def test_rafa_labels_replace_invalid_judge(tmp_path: Path) -> None:
    ids = EVID[:10]
    run = make_run(tmp_path / "a", ids, useful=0)
    review = write_review(tmp_path, run, ids, "s", "s")
    rep = compute(run, None, SET, BAD, small_gates(tmp_path), review)
    r, m = row(rep)
    assert rep.labels_used
    assert m["useful"].hits == 10
    assert r.verdict == GO
    assert rep.overall == GO


def test_invalid_judge_without_full_coverage(tmp_path: Path) -> None:
    ids = EVID[:10]
    run = make_run(tmp_path / "a", ids, useful=10)
    review = write_review(tmp_path, run, ids[:5], "n", "n")
    rep = compute(run, None, SET, BAD, small_gates(tmp_path), review)
    r, m = row(rep)
    assert not rep.labels_used
    assert m["useful"].hits == 10
    assert r.judge_note == "juiz inválido"
    assert rep.overall == REPEAT
    assert "juiz inválido" in render(rep)


def test_no_agreement_cannot_be_go(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10)
    assert compute(run, None, SET, None, small_gates(tmp_path)).overall == REPEAT


def test_code_fix_and_unmeasured(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10, model="outro")
    rep = compute(run, None, SET, GOOD, small_gates(tmp_path))
    ev = [t for t in TRUTHS.values() if not t.expected_not_enough_evidence]
    assert rep.code_fix == (sum(t.code_fix for t in ev), len(ev))
    text = render(rep)
    assert "qwen3:4b" in text
    assert "MTTI" in text
    assert "D-35" in text


def test_cli_exit_codes(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10)
    out = tmp_path / "docs" / "rep.md"
    args = [
        "report",
        "--local",
        str(run),
        "--set",
        str(SET),
        "--out",
        str(out),
        "--gates",
        str(GATES),
    ]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 5
    assert out.exists()
    res = CliRunner().invoke(
        app, [*args[:-2], "--local", str(tmp_path / "nada"), "--gates", str(GATES)]
    )
    assert res.exit_code == 2
