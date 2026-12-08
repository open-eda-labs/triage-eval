import csv
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from triage_eval.audit import COLUMNS, _cell, sample, score
from triage_eval.canary import CANARIES, CANARY_CORES
from triage_eval.cli import app
from triage_eval.jsonl import read_jsonl, write_jsonl
from triage_eval.models import Case, RunResult, Truth, Verdict

ROOT = Path(__file__).parent.parent
SET = ROOT / "eval/replay-set/v1"
CASES = read_jsonl(SET / "cases.jsonl", Case)
TRUTHS = {t.case_id: t for t in read_jsonl(SET / "truth.jsonl", Truth)}
MODEL = "testado-secreto"


def make_run(path: Path, n_per_type: int = 3, no_evidence_none: bool = False) -> Path:
    path.mkdir(parents=True)
    seen: dict[str, int] = {}
    chosen: list[Case] = []
    for c in CASES:
        if TRUTHS[c.case_id].expected_not_enough_evidence != no_evidence_none and not (
            no_evidence_none and seen.get(c.alert_type, 0) == 0
        ):
            continue
        if seen.get(c.alert_type, 0) < n_per_type:
            seen[c.alert_type] = seen.get(c.alert_type, 0) + 1
            chosen.append(c)
    rec = {
        "kind": "triage",
        "status": "recommended",
        "versions": {"schema": "0.1.0", "prompt": "triage.v1", "model": MODEL},
        "hypotheses": [],
        "not_enough_evidence": False,
        "suggested_action": {"type": "investigate", "text": "t"},
    }
    write_jsonl(
        path / "results.jsonl",
        [
            RunResult(
                case_id=c.case_id,
                model=MODEL,
                recommendation=rec,
                latency_s=1.0,
                attempts=1,
                tokens_in=None,
                tokens_out=None,
            )
            for c in chosen
        ],
    )
    write_jsonl(
        path / "verdicts.jsonl",
        [
            Verdict(
                case_id=c.case_id,
                judge_model="j",
                hypothesis_categories=[],
                useful=True,
                cause_in_top3=None if TRUTHS[c.case_id].expected_not_enough_evidence else True,
                wrong_high_confidence=False,
                rationale="ok",
            )
            for c in chosen
        ],
    )
    return path


def read_rows(p: Path) -> list[list[str]]:
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines(keepends=True) if ln[0] != "#"]
    return list(csv.reader(lines))


def fill(csv_path: Path, useful: list[str], cause: list[str]) -> None:
    rows = read_rows(csv_path)
    head = csv_path.read_text(encoding="utf-8").split(",".join(COLUMNS))[0]
    for r, u, c in zip(rows[1:], useful, cause, strict=True):
        r[6] = u
        if r[7] != "-":
            r[7] = c
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write(head)
        csv.writer(f, lineterminator="\n").writerows(rows)


def test_seed_estavel_e_tres_por_tipo(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    a = sample([run], SET, 7, out_dir=tmp_path / "a")
    b = sample([run], SET, 7, out_dir=tmp_path / "b")
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    rows = read_rows(a)
    assert tuple(rows[0]) == COLUMNS
    assert len(rows) == 16
    assert [r[0] for r in rows[1:]] == [f"r{i:02d}" for i in range(1, 16)]
    types = [r[1] for r in rows[1:]]
    assert all(types.count(t) == 3 for t in set(types))
    assert len(set(types)) == 5


def test_csv_sem_identificacao(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    text = sample([run], SET, 1, out_dir=tmp_path / "o").read_text(encoding="utf-8")
    assert "rule_name" not in text
    assert MODEL not in text
    assert "versions" not in text
    assert not any(c.case_id in text for c in CASES)
    assert not any(c in text for c in (*CANARIES, *CANARY_CORES))
    key = json.loads((tmp_path / "o/blind-review.key.json").read_text(encoding="utf-8"))
    assert key["r01"]["run"] == str(run)


def test_all_toma_todos(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run", n_per_type=4)
    assert len(read_rows(sample([run], SET, 1, all_cases=True, out_dir=tmp_path / "o"))) == 21


def test_sem_evidencia_prefill_hifen(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run", n_per_type=1, no_evidence_none=True)
    rows = read_rows(sample([run], SET, 1, per_type=1, out_dir=tmp_path / "o"))[1:]
    assert all(r[7] == "-" for r in rows)


def test_leitura_aceita_variantes(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    vals = ["s", "sim", "S", " SIM ", "n", "não", "nao", "NÃO"] + ["s"] * 7
    fill(p, vals, vals)
    a = score(p, tmp_path / "blind-review.key.json", 0.8)
    assert a.n == 15
    assert a.useful == pytest.approx(11 / 15)


def test_vazio_cita_linha(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    fill(p, ["s"] * 15, ["s"] * 15)
    rows = read_rows(p)
    rows[2][6] = ""
    head = p.read_text(encoding="utf-8").split(",".join(COLUMNS))[0]
    with p.open("w", encoding="utf-8", newline="") as f:
        f.write(head)
        csv.writer(f, lineterminator="\n").writerows(rows)
    n_comments = head.count("\n")
    with pytest.raises(ValueError, match=f"linha {n_comments + 3}"):
        score(p, tmp_path / "blind-review.key.json", 0.8)


def test_hifen_so_em_linha_sem_evidencia(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    fill(p, ["s"] * 15, ["-"] * 15)
    with pytest.raises(ValueError, match="cause_in_top3"):
        score(p, tmp_path / "blind-review.key.json", 0.8)


@pytest.mark.parametrize(
    ("wrong_u", "wrong_c", "valid"), [(3, 3, True), (4, 0, False), (0, 4, False)]
)
def test_validade_12_de_15(tmp_path: Path, wrong_u: int, wrong_c: int, valid: bool) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    fill(p, ["n"] * wrong_u + ["s"] * (15 - wrong_u), ["n"] * wrong_c + ["s"] * (15 - wrong_c))
    a = score(p, tmp_path / "blind-review.key.json", 0.8)
    assert a.valid is valid


def test_cli(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    r = CliRunner().invoke(
        app, ["audit", "sample", "--run", str(run), "--set", str(SET), "--out-dir", str(tmp_path)]
    )
    assert r.exit_code == 0
    p = tmp_path / "blind-review.csv"
    args = ["audit", "score", "--csv", str(p), "--key", str(tmp_path / "blind-review.key.json")]
    assert CliRunner().invoke(app, args).exit_code == 2
    fill(p, ["s"] * 15, ["s"] * 15)
    assert CliRunner().invoke(app, args).exit_code == 0
    fill(p, ["n"] * 15, ["n"] * 15)
    assert CliRunner().invoke(app, args).exit_code == 4


def resave(p: Path, delim: str, bom: bool, quote_comments: bool) -> None:
    out: list[str] = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            cells = [ln, *[""] * (len(COLUMNS) - 1)] if quote_comments else None
            out.append(
                delim.join(['"' + ln.replace('"', '""') + '"', *[""] * (len(COLUMNS) - 1)])
                if cells
                else ln.replace(",", ";")
            )
        else:
            row = next(csv.reader([ln]))
            out.append(delim.join('"' + c.replace('"', '""') + '"' for c in row))
    p.write_text(("﻿" if bom else "") + "\n".join(out) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("delim", "bom", "quoted"), [(";", False, True), (",", True, False), (",", False, True)]
)
def test_reexportado_por_planilha(tmp_path: Path, delim: str, bom: bool, quoted: bool) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    fill(p, ["n", "s", "não"] + ["s"] * 12, ["n", "nao", "s"] + ["s"] * 12)
    key = tmp_path / "blind-review.key.json"
    want = score(p, key, 0.8)
    resave(p, delim, bom, quoted)
    assert score(p, key, 0.8) == want


def test_tipo_com_poucos_casos(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run", n_per_type=2)
    with pytest.raises(ValueError, match=r"só 2 casos elegíveis, pedidos 3"):
        sample([run], SET, 1, out_dir=tmp_path / "o")


def test_case_id_fora_do_conjunto(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    for name in ("results", "verdicts"):
        f = run / f"{name}.jsonl"
        lines = f.read_text(encoding="utf-8").splitlines()
        cid = json.loads(lines[0])["case_id"]
        f.write_text("\n".join([lines[0].replace(cid, "zzz"), *lines]) + "\n")
    with pytest.raises(ValueError, match="zzz"):
        sample([run], SET, 1, out_dir=tmp_path / "o")


def test_all_writes_own_files_and_is_refused_as_validation(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    p15 = sample([run], SET, 1, out_dir=tmp_path)
    before = (p15.read_text(), (tmp_path / "blind-review.key.json").read_text())
    pall = sample([run], SET, 1, all_cases=True, out_dir=tmp_path)
    assert pall.name == "blind-review-all.csv"
    assert (p15.read_text(), (tmp_path / "blind-review.key.json").read_text()) == before
    with pytest.raises(ValueError, match="--all"):
        score(pall, tmp_path / "blind-review-all.key.json", 0.8)


def test_threshold_comes_from_gates_file(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    fill(p, ["n"] + ["s"] * 14, ["s"] * 15)  # 14/15 = 0,93
    args = ["audit", "score", "--csv", str(p), "--key", str(tmp_path / "blind-review.key.json")]
    gates = tmp_path / "g.yaml"
    gates.write_text(
        (ROOT / "gates/g-p1.yaml")
        .read_text(encoding="utf-8")
        .replace("judge_agreement_min: 0.80", "judge_agreement_min: 0.99")
    )
    assert CliRunner().invoke(app, args).exit_code == 0
    assert CliRunner().invoke(app, [*args, "--gates", str(gates)]).exit_code == 4


def test_review_id_without_verdict_is_value_error(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    fill(p, ["s"] * 15, ["s"] * 15)
    kept = (run / "verdicts.jsonl").read_text().splitlines()[1:]
    (run / "verdicts.jsonl").write_text("\n".join(kept) + "\n")
    with pytest.raises(ValueError, match="sem veredicto"):
        score(p, tmp_path / "blind-review.key.json", 0.8)


def copy_set(tmp_path: Path, drop_from: str, case_id: str) -> Path:
    dest = tmp_path / "set" / "v1"
    shutil.copytree(SET, dest)
    f = dest / drop_from
    f.write_text(
        "".join(
            ln
            for ln in f.read_text(encoding="utf-8").splitlines(keepends=True)
            if case_id not in ln
        ),
        encoding="utf-8",
    )
    return dest


@pytest.mark.parametrize("missing", ["cases.jsonl", "truth.jsonl"])
def test_case_in_only_one_of_cases_and_truth(tmp_path: Path, missing: str) -> None:
    run = make_run(tmp_path / "run")
    cid = read_jsonl(run / "results.jsonl", RunResult)[0].case_id
    other = copy_set(tmp_path, missing, cid)
    with pytest.raises(ValueError, match=cid):
        sample([run], other, 1, out_dir=tmp_path / "o")


def test_judge_errors_and_orphan_verdicts_leave_the_pool(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run", n_per_type=4)
    results = read_jsonl(run / "results.jsonl", RunResult)
    verdicts = read_jsonl(run / "verdicts.jsonl", Verdict)
    write_jsonl(run / "results.jsonl", results[1:])  # veredicto 0 sem resultado
    write_jsonl(
        run / "verdicts.jsonl",
        [verdicts[0], verdicts[1].model_copy(update={"judge_error": True}), *verdicts[2:]],
    )
    rows = read_rows(sample([run], SET, 1, all_cases=True, out_dir=tmp_path / "o"))
    assert len(rows) == 1 + 20 - 2


def test_pool_order_ignores_run_argument_order(tmp_path: Path) -> None:
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    sample([a, b], SET, 3, all_cases=True, out_dir=tmp_path / "ab")
    sample([b, a], SET, 3, all_cases=True, out_dir=tmp_path / "ba")
    for name in ("blind-review-all.csv", "blind-review-all.key.json"):
        assert (tmp_path / "ab" / name).read_text(encoding="utf-8") == (
            tmp_path / "ba" / name
        ).read_text(encoding="utf-8")


def test_out_dir_parents_and_key_format(tmp_path: Path) -> None:
    run = make_run(tmp_path / "rodada-ç")
    out = tmp_path / "x" / "y"
    sample([run], SET, 1, out_dir=out)
    key = json.loads((out / "blind-review.key.json").read_text(encoding="utf-8"))
    text = (out / "blind-review.key.json").read_text(encoding="utf-8")
    assert text == json.dumps(key, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    assert "rodada-ç" in text


def test_cell_is_sorted_and_keeps_accents() -> None:
    assert _cell({"b": 1, "a": "ação"}) == '{"a": "ação", "b": 1}'


def test_default_sample_is_not_all(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run", n_per_type=4)
    assert len(read_rows(sample([run], SET, 1, out_dir=tmp_path))) == 16


def test_wrong_column_count_is_value_error(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    p = sample([run], SET, 1, out_dir=tmp_path)
    fill(p, ["s"] * 15, ["s"] * 15)
    with p.open("a", encoding="utf-8") as f:
        f.write("r01,s\n")
    with pytest.raises(ValueError, match="número de colunas inesperado"):
        score(p, tmp_path / "blind-review.key.json", 0.8)
