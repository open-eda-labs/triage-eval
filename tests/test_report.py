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
    (path / "meta.json").write_text(
        json.dumps({"model": model, "api_model": model, "set_version": "v1"}), encoding="utf-8"
    )
    (path / "judge-meta.json").write_text(
        json.dumps({"judge_model": "juiz", "rubric_sha256": "r"}), encoding="utf-8"
    )
    # como o judge real: casos não úteis e julgados
    retry = [v.case_id for v in verdicts if not v.useful and not v.judge_error]
    (path / "retry-cases.txt").write_text("".join(f"{c}\n" for c in retry), encoding="utf-8")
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
    with pytest.raises(ValueError, match="limiares"):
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
    assert all(m.verdict == NO_GO for r in rep.rows for m in r.metrics if m.name == "canaries")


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
    rep = compute(run, None, SET, BAD, small_gates(tmp_path), labels=review)
    r, m = row(rep)
    assert rep.labels_used
    assert m["useful"].hits == 10
    # wrong_high_confidence só vem do juiz: com juiz inválido não passa de repetir
    assert m["wrong_high_confidence"].verdict == REPEAT
    assert m["wrong_high_confidence"].note == "juiz; não auditado"
    assert "(juiz; não auditado)" in render(rep)
    assert r.verdict == REPEAT
    assert rep.overall == REPEAT


def test_invalid_judge_without_full_coverage(tmp_path: Path) -> None:
    ids = EVID[:10]
    run = make_run(tmp_path / "a", ids, useful=10)
    review = write_review(tmp_path, run, ids[:5], "n", "n")
    rep = compute(run, None, SET, BAD, small_gates(tmp_path), labels=review)
    r, m = row(rep)
    assert not rep.labels_used
    assert m["useful"].hits == 10
    assert r.judge_note.startswith("juiz inválido")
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


def test_decision_row_is_combined(tmp_path: Path) -> None:
    ids = EVID[:10]
    local = make_run(tmp_path / "a", ids, useful=4)
    retry = make_run(tmp_path / "b", ids[4:], useful=3, model="gemma")
    rep = compute(local, retry, SET, GOOD, small_gates(tmp_path))
    rl, ml = row(rep)
    rc, mc = row(rep, "local + Gemma")
    assert ml["useful"].verdict == REPEAT
    assert rl.verdict == REPEAT
    assert mc["useful"].value == Fraction(7, 10)
    assert rc.verdict == GO
    assert rep.overall == GO
    text = render(rep)
    assert "limite superior" in text
    assert "Gemma (casos refeitos)" in text


def test_latency_is_global_gate(tmp_path: Path) -> None:
    ids = EVID[:10]
    local = make_run(tmp_path / "a", ids, useful=4, latency=200.0)
    retry = make_run(tmp_path / "b", ids[4:], useful=6, model="gemma")
    rep = compute(local, retry, SET, GOOD, small_gates(tmp_path))
    assert row(rep, "local + Gemma")[0].verdict == GO
    assert rep.overall == NO_GO


def test_invalid_judge_retry_not_covered(tmp_path: Path) -> None:
    local_ids, retry_ids = EVID[:40], EVID[:30]
    local = make_run(tmp_path / "a", local_ids, useful=0)
    retry = make_run(tmp_path / "b", retry_ids, useful=30, model="gemma")
    review = write_review(tmp_path, local, local_ids, "s", "s")
    rep = compute(local, retry, SET, BAD, small_gates(tmp_path), labels=review)
    rc, _ = row(rep, "local + Gemma")
    assert rc.verdict == REPEAT
    assert "rótulos do Rafa não cobrem os casos refeitos" in rc.judge_note
    assert rep.overall == REPEAT


def test_canary_only_in_retry(tmp_path: Path) -> None:
    ids = EVID[:10]
    local = make_run(tmp_path / "a", ids, useful=10)
    retry = make_run(tmp_path / "b", ids[:3], useful=3, model="gemma")
    (local / "retry-cases.txt").write_text("".join(f"{c}\n" for c in ids), encoding="utf-8")
    (retry / "note.txt").write_text(CANARIES[0], encoding="utf-8")
    rep = compute(local, retry, SET, GOOD, small_gates(tmp_path))
    assert rep.canary_findings >= 1
    assert rep.overall == NO_GO
    assert all(r.verdict == NO_GO for r in rep.rows)


def test_retry_judge_error_listed(tmp_path: Path) -> None:
    ids = EVID[:10]
    local = make_run(tmp_path / "a", ids, useful=10)
    retry = make_run(tmp_path / "b", ids[:3], useful=3, model="gemma", errors={ids[0]})
    (local / "retry-cases.txt").write_text("".join(f"{c}\n" for c in ids), encoding="utf-8")
    rep = compute(local, retry, SET, GOOD, small_gates(tmp_path))
    assert rep.judge_errors["retry"] == [ids[0]]
    # o caso com erro do juiz no retry sai da linha combinada em vez de voltar ao local
    assert row(rep, "local + Gemma")[0].n == 9
    assert row(rep, "Gemma (casos refeitos)")[0].n == 2


def test_n_zero_all_judge_errors(tmp_path: Path) -> None:
    ids = EVID[:3]
    run = make_run(tmp_path / "a", ids, errors=set(ids))
    rep = compute(run, None, SET, GOOD, small_gates(tmp_path, 1))
    assert rep.overall == REPEAT
    assert row(rep)[0].n == 0
    render(rep)


def test_missing_files_are_portuguese_value_errors(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10)
    (run / "judge-meta.json").unlink()
    with pytest.raises(ValueError, match="ausente ou inválido"):
        compute(run, None, SET, GOOD, small_gates(tmp_path))
    bad = tmp_path / "bad.yaml"
    bad.write_text("metrics: [", encoding="utf-8")
    with pytest.raises(ValueError, match="limiares"):
        load_gates(bad)
    run2 = make_run(tmp_path / "b", EVID[:10], useful=0)
    review = write_review(tmp_path, run2, EVID[:10], "s", "s")
    with pytest.raises(ValueError, match="chave"):
        compute(
            run2, None, SET, BAD, small_gates(tmp_path), labels=(review[0], tmp_path / "nada.json")
        )


def write_review_runs(tmp_path: Path, parts: list[tuple[Path, list[str]]]) -> tuple[Path, Path]:
    key = {
        f"r{i:02d}": {"run": str(run), "case_id": c}
        for i, (run, c) in enumerate([(r, c) for r, ids in parts for c in ids], 1)
    }
    kp = tmp_path / "k2.json"
    kp.write_text(json.dumps(key), encoding="utf-8")
    cp = tmp_path / "r2.csv"
    with cp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for rid in key:
            w.writerow([rid, "t", "{}", "[]", "{}", "{}", "s", "s", ""])
    return cp, kp


def _pair(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    ids = EVID[:10]
    local = make_run(tmp_path / "a", ids, useful=2)
    retry = make_run(tmp_path / "b", ids[2:], useful=8, model="gemma")
    return local, retry, ids


def test_valid_judge_requires_audit_of_exactly_the_reported_runs(tmp_path: Path) -> None:
    local, retry, ids = _pair(tmp_path)
    both = write_review_runs(tmp_path, [(local, ids[:2]), (retry, ids[2:4])])
    assert compute(local, retry, SET, GOOD, small_gates(tmp_path), both).overall == GO
    only_local = write_review_runs(tmp_path, [(local, ids[:3])])
    rep = compute(local, retry, SET, GOOD, small_gates(tmp_path), only_local)
    assert rep.overall == REPEAT
    assert "não cobre" in render(rep)
    # a chave nomeia a rodada refeita, mas o CSV não tem nenhuma linha dela
    key = json.loads(both[1].read_text())
    gone = tuple(k + "," for k, v in key.items() if v["run"] == str(retry))
    lines = both[0].read_text().splitlines()
    both[0].write_text("\n".join(ln for ln in lines if not ln.startswith(gone)) + "\n")
    assert compute(local, retry, SET, GOOD, small_gates(tmp_path), both).overall == REPEAT


def test_judge_or_rubric_differing_between_runs_is_invalid(tmp_path: Path) -> None:
    local, retry, ids = _pair(tmp_path)
    both = write_review_runs(tmp_path, [(local, ids[:2]), (retry, ids[2:4])])
    (retry / "judge-meta.json").write_text(
        json.dumps({"judge_model": "juiz", "rubric_sha256": "outra"}), encoding="utf-8"
    )
    assert compute(local, retry, SET, GOOD, small_gates(tmp_path), both).overall == REPEAT


def test_retry_with_case_outside_retry_cases_raises(tmp_path: Path) -> None:
    local, retry, _ = _pair(tmp_path)
    (local / "retry-cases.txt").write_text(EVID[2] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="retry-cases"):
        compute(local, retry, SET, GOOD, small_gates(tmp_path))


def test_set_version_must_match_set_dir(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10)
    (run / "meta.json").write_text(
        json.dumps({"model": "m", "api_model": "m", "set_version": "v0"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="v0"):
        compute(run, None, SET, GOOD, small_gates(tmp_path))


def test_judge_equal_to_tested_model_refused(tmp_path: Path) -> None:
    run = make_run(tmp_path / "a", EVID[:10], useful=10, model="juiz")
    with pytest.raises(ValueError, match="mesmo modelo"):
        compute(run, None, SET, GOOD, small_gates(tmp_path))
