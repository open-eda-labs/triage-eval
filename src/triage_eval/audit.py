"""Auditoria cega: amostra casos sem identificar a configuração e mede a concordância com o juiz."""

import csv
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
THRESHOLD = 0.80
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


def _cell(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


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
    pool: list[tuple[Path, RunResult, Verdict]] = []
    for run in verdict_runs:
        results = {r.case_id: r for r in read_jsonl(run / "results.jsonl", RunResult)}
        for v in read_jsonl(run / "verdicts.jsonl", Verdict):
            if not v.judge_error and v.case_id in results:
                pool.append((run, results[v.case_id], v))
    pool.sort(key=lambda p: (str(p[0]), p[1].case_id))
    rng = random.Random(seed)
    if all_cases:
        chosen = pool
    else:
        by_type: dict[str, list[tuple[Path, RunResult, Verdict]]] = defaultdict(list)
        for p in pool:
            by_type[cases[p[1].case_id].alert_type].append(p)
        chosen = [
            p
            for t in sorted(by_type)
            for p in rng.sample(by_type[t], min(per_type, len(by_type[t])))
        ]
    rng.shuffle(chosen)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "blind-review.csv"
    key: dict[str, dict[str, str]] = {}
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(DEFINITIONS) + "\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for i, (run, res, ver) in enumerate(chosen, 1):
            case, truth = cases[res.case_id], truths[res.case_id]
            rid = f"r{i:02d}"
            key[rid] = {"run": str(run), "case_id": case.case_id}
            w.writerow(
                [
                    rid,
                    case.alert_type,
                    # sem rule_name, como no pedido ao juiz
                    _cell({k: v for k, v in case.alert_event["data"].items() if k != "rule_name"}),
                    _cell([e.model_dump() for e in case.evidence]),
                    _cell({k: res.recommendation[k] for k in REC_KEYS if k in res.recommendation}),
                    _cell(
                        {
                            "cause_category": truth.cause_category,
                            "cause": truth.cause,
                            "acceptable_actions": truth.acceptable_actions,
                            "expected_not_enough_evidence": truth.expected_not_enough_evidence,
                        }
                    ),
                    "",
                    NO_VALUE if ver.cause_in_top3 is None else "",
                    "",
                ]
            )
    (out_dir / "blind-review.key.json").write_text(
        json.dumps(key, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return csv_path


def _parse(cell: str, line: int, column: str) -> bool:
    v = cell.strip().lower()
    if v in ("s", "sim"):
        return True
    if v in ("n", "não", "nao"):
        return False
    raise ValueError(f"linha {line}: valor inválido em {column}: {cell!r}")


def _records(path: Path) -> Iterator[tuple[int, list[str]]]:
    # Números de linha do arquivo, contando os comentários.
    lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    last = [0]

    def feed() -> Iterator[str]:
        for i, ln in enumerate(lines, 1):
            if not ln.startswith("#"):
                last[0] = i
                yield ln

    for row in csv.reader(feed()):
        yield last[0], row


def score(csv_path: Path, key_path: Path) -> Agreement:
    key: dict[str, dict[str, str]] = json.loads(key_path.read_text(encoding="utf-8"))
    verdicts: dict[tuple[str, str], Verdict] = {}
    n = u_ok = c_ok = c_n = 0
    header = False
    for line, row in _records(csv_path):
        if not header:
            if tuple(row) != COLUMNS:
                raise ValueError(f"linha {line}: cabeçalho inesperado")
            header = True
            continue
        if len(row) != len(COLUMNS):
            raise ValueError(f"linha {line}: número de colunas inesperado")
        rec = dict(zip(COLUMNS, row, strict=True))
        if rec["review_id"] not in key:
            raise ValueError(f"linha {line}: review_id {rec['review_id']!r} fora da chave")
        k = key[rec["review_id"]]
        if (k["run"], k["case_id"]) not in verdicts:
            for v in read_jsonl(Path(k["run"]) / "verdicts.jsonl", Verdict):
                verdicts[(k["run"], v.case_id)] = v
        v = verdicts[(k["run"], k["case_id"])]
        n += 1
        u_ok += _parse(rec["useful"], line, "useful") == v.useful
        if v.cause_in_top3 is not None:
            c_n += 1
            c_ok += _parse(rec["cause_in_top3"], line, "cause_in_top3") == v.cause_in_top3
    if not header:
        raise ValueError("CSV sem cabeçalho")
    useful = u_ok / n if n else 0.0
    cause = c_ok / c_n if c_n else 1.0
    return Agreement(n, useful, cause, useful >= THRESHOLD and cause >= THRESHOLD)
