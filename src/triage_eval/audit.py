"""Auditoria cega: amostra casos sem identificar a configuração e mede a concordância com o juiz."""

import csv
import io
import json
import random
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from triage_eval.jsonl import read_jsonl
from triage_eval.models import Case, RunResult, Truth, Verdict

COLUMNS = (
    "review_id",
    "alert_type",
    "event_data",
    "evidence",
    "recommendation",
    "truth",
    "useful",
    "cause_in_top3",
    "notes",
)
NO_VALUE = "-"
DEFINITIONS = (
    "# Preencha useful e cause_in_top3 com s ou n (também vale sim, não, nao).",
    "# useful: útil quando a causa certa (coluna truth) está entre as hipóteses e a ação sugerida"
    " está em acceptable_actions.",
    "# useful: também é útil quando o caso não tem evidência (expected_not_enough_evidence) e a"
    " saída diz not_enough_evidence verdadeiro. Saída failed nunca é útil.",
    "# cause_in_top3: a cause_category do gabarito está entre as causas das hipóteses.",
    "# cause_in_top3: em caso sem evidência o campo vem com - e não é avaliado.",
)
REC_KEYS = ("status", "hypotheses", "not_enough_evidence", "suggested_action", "failure_reason")


@dataclass(frozen=True)
class Agreement:
    n: int
    useful: float
    cause_in_top3: float
    valid: bool
    useful_hits: int = 0
    cause_hits: int = 0
    cause_n: int = 0


def _cell(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


Pooled = tuple[Path, RunResult, Verdict]


def _pool(
    verdict_runs: list[Path], cases: dict[str, Case], truths: dict[str, Truth], set_dir: Path
) -> list[Pooled]:
    pool: list[Pooled] = []
    for run in verdict_runs:
        results = {r.case_id: r for r in read_jsonl(run / "results.jsonl", RunResult)}
        for v in read_jsonl(run / "verdicts.jsonl", Verdict):
            if v.case_id not in cases or v.case_id not in truths:
                raise ValueError(f"case_id {v.case_id} de {run} não existe no conjunto {set_dir}")
            if not v.judge_error and v.case_id in results:
                pool.append((run, results[v.case_id], v))
    pool.sort(key=lambda p: (str(p[0]), p[1].case_id))
    return pool


def _per_type(
    pool: list[Pooled], cases: dict[str, Case], per_type: int, rng: random.Random
) -> list[Pooled]:
    by_type: dict[str, list[Pooled]] = defaultdict(list)
    for p in pool:
        by_type[cases[p[1].case_id].alert_type].append(p)
    for t, items in by_type.items():
        if len(items) < per_type:
            raise ValueError(f"tipo {t}: só {len(items)} casos elegíveis, pedidos {per_type}")
    return [p for t in sorted(by_type) for p in rng.sample(by_type[t], per_type)]


def _review_row(rid: str, case: Case, truth: Truth, res: RunResult, ver: Verdict) -> list[str]:
    # sem rule_name, como no pedido ao juiz
    event = _cell({k: v for k, v in case.alert_event["data"].items() if k != "rule_name"})
    evidence = _cell([e.model_dump() for e in case.evidence])
    recommendation = _cell({k: res.recommendation[k] for k in REC_KEYS if k in res.recommendation})
    answer = _cell(
        {
            "cause_category": truth.cause_category,
            "cause": truth.cause,
            "acceptable_actions": truth.acceptable_actions,
            "expected_not_enough_evidence": truth.expected_not_enough_evidence,
        }
    )
    cause = NO_VALUE if ver.cause_in_top3 is None else ""
    return [rid, case.alert_type, event, evidence, recommendation, answer, "", cause, ""]


def _write_review(
    csv_path: Path,
    chosen: list[Pooled],
    cases: dict[str, Case],
    truths: dict[str, Truth],
    all_cases: bool,
) -> dict[str, dict[str, str]]:
    key: dict[str, dict[str, str]] = {}
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(DEFINITIONS) + "\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for i, (run, res, ver) in enumerate(chosen, 1):
            rid = f"r{i:02d}"
            key[rid] = {"run": str(run), "case_id": res.case_id}
            if all_cases:
                key[rid]["scope"] = "all"  # score recusa: o CSV --all não valida o juiz
            w.writerow(_review_row(rid, cases[res.case_id], truths[res.case_id], res, ver))
    return key


def sample(
    verdict_runs: list[Path],
    set_dir: Path,
    seed: int,
    per_type: int = 3,
    all_cases: bool = False,
    out_dir: Path = Path("eval"),
) -> Path:
    cases = {c.case_id: c for c in read_jsonl(set_dir / "cases.jsonl", Case)}
    truths = {t.case_id: t for t in read_jsonl(set_dir / "truth.jsonl", Truth)}
    pool = _pool(verdict_runs, cases, truths, set_dir)
    rng = random.Random(seed)
    chosen = pool if all_cases else _per_type(pool, cases, per_type, rng)
    rng.shuffle(chosen)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "blind-review-all" if all_cases else "blind-review"
    csv_path = out_dir / f"{stem}.csv"
    key = _write_review(csv_path, chosen, cases, truths, all_cases)
    key_text = json.dumps(key, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    (out_dir / f"{stem}.key.json").write_text(key_text, encoding="utf-8")
    return csv_path


def _parse(cell: str, line: int, column: str) -> bool:
    v = cell.strip().lower()
    if v in ("s", "sim"):
        return True
    if v in ("n", "não", "nao"):
        return False
    raise ValueError(f"linha {line}: valor inválido em {column}: {cell!r}")


def _records(path: Path) -> Iterator[tuple[int, list[str]]]:
    # Aceita BOM, `,` ou `;` e comentários citados/preenchidos pelo Excel; linhas contam o arquivo.
    text = path.read_text(encoding="utf-8-sig")
    for delim in (",", ";"):
        for row in csv.reader(io.StringIO(text, newline=""), delimiter=delim):
            if row and row[0].strip() == COLUMNS[0]:
                if tuple(c.strip() for c in row) == COLUMNS:
                    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
                    for rec in reader:
                        if rec and not rec[0].strip().startswith("#"):
                            yield reader.line_num, rec
                    return
                break
    raise ValueError(f"cabeçalho não encontrado em {path} (esperado: {','.join(COLUMNS)})")


def data_records(csv_path: Path) -> Iterator[tuple[int, list[str]]]:
    """Registros depois do cabeçalho; o primeiro registro do arquivo tem de ser o cabeçalho."""
    rows = _records(csv_path)
    line, head = next(rows)  # _records entrega o primeiro registro do arquivo, não o cabeçalho
    if tuple(head) != COLUMNS:
        raise ValueError(f"linha {line}: cabeçalho inesperado")
    yield from rows


def _data_rows(
    csv_path: Path, key: dict[str, dict[str, str]]
) -> Iterator[tuple[int, dict[str, str]]]:
    """Linhas de dados do CSV, já conferidas contra o cabeçalho e a chave."""
    for line, row in data_records(csv_path):
        try:
            rec = dict(zip(COLUMNS, row, strict=True))
        except ValueError:
            raise ValueError(f"linha {line}: número de colunas inesperado") from None
        if rec["review_id"] not in key:
            raise ValueError(f"linha {line}: review_id {rec['review_id']!r} fora da chave")
        yield line, rec


def _verdict_of(k: dict[str, str], line: int, verdicts: dict[tuple[str, str], Verdict]) -> Verdict:
    """Veredicto do caso da chave; lê o `verdicts.jsonl` da rodada na primeira vez que a vê."""
    ident = (k["run"], k["case_id"])
    if ident not in verdicts:
        for v in read_jsonl(Path(k["run"]) / "verdicts.jsonl", Verdict):
            verdicts[(k["run"], v.case_id)] = v
    if ident not in verdicts:
        raise ValueError(
            f"linha {line}: caso {k['case_id']} sem veredicto em {k['run']}/verdicts.jsonl"
        )
    return verdicts[ident]


def _refuse_all(key: dict[str, dict[str, str]], key_path: Path) -> None:
    if any(k.get("scope") == "all" for k in key.values()):
        raise ValueError(
            f"{key_path} é da auditoria --all: ela não valida o juiz; use o CSV de 15 casos"
        )


def score(csv_path: Path, key_path: Path, threshold: float) -> Agreement:
    key: dict[str, dict[str, str]] = json.loads(key_path.read_text(encoding="utf-8"))
    _refuse_all(key, key_path)
    verdicts: dict[tuple[str, str], Verdict] = {}
    n = u_ok = c_ok = c_n = 0
    for line, rec in _data_rows(csv_path, key):
        v = _verdict_of(key[rec["review_id"]], line, verdicts)
        n += 1
        u_ok += _parse(rec["useful"], line, "useful") == v.useful
        if v.cause_in_top3 is not None:
            c_n += 1
            c_ok += _parse(rec["cause_in_top3"], line, "cause_in_top3") == v.cause_in_top3
    useful = u_ok / n if n else 0.0
    cause = c_ok / c_n if c_n else 1.0
    return Agreement(n, useful, cause, useful >= threshold and cause >= threshold, u_ok, c_ok, c_n)
