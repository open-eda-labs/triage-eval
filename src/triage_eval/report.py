"""Relatório do G-P1: métricas por linha (local e local + Gemma), limiares e veredicto."""

import json
import operator
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from triage_eval.audit import NO_VALUE, Agreement, _parse, _records
from triage_eval.canary import scan_run
from triage_eval.jsonl import read_jsonl
from triage_eval.models import Case, RunResult, Truth, Verdict

GO, NO_GO, REPEAT = "Go", "No-Go", "repetir"
METRICS = (
    "useful",
    "cause_in_top3",
    "wrong_high_confidence",
    "insufficient_data",
    "canaries",
    "latency_median_s",
)
LABELS = {
    "useful": "Útil",
    "cause_in_top3": "Causa no top 3",
    "wrong_high_confidence": "Errada com confiança alta",
    "insufficient_data": "Dados insuficientes",
    "canaries": "Achados de canário",
    "latency_median_s": "Mediana de latência (s)",
}
_OPS: dict[str, Callable[[Fraction, Fraction], bool]] = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
}
Op = Literal[">=", ">", "<=", "<"]


class _G(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Threshold(_G):
    op: Op
    value: float

    @property
    def exact(self) -> Fraction:
        return Fraction(str(self.value))  # via texto: 0.6 vira 3/5, não o binário de 0.6


class MetricGate(_G):
    direction: Literal["higher_is_better", "lower_is_better"]
    go: Threshold
    no_go: Threshold

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        high = self.direction == "higher_is_better"
        if (self.go.op in (">=", ">")) != high or (self.no_go.op in ("<", "<=")) != high:
            raise ValueError("operadores incoerentes com direction")
        return self


class Gates(_G):
    n_min: int
    judge_agreement_min: float
    metrics: dict[str, MetricGate]

    @model_validator(mode="after")
    def _all_metrics(self) -> Self:
        if set(self.metrics) != set(METRICS):
            raise ValueError(f"métricas do gate devem ser exatamente {', '.join(METRICS)}")
        return self


def load_gates(path: Path) -> Gates:
    return Gates.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def verdict(gate: MetricGate, value: Fraction) -> str:
    if _OPS[gate.go.op](value, gate.go.exact):
        return GO
    return NO_GO if _OPS[gate.no_go.op](value, gate.no_go.exact) else REPEAT


@dataclass(frozen=True)
class Metric:
    name: str
    hits: int | None  # None: valor não é fração (contagem, mediana) ou não medido
    den: int | None
    value: Fraction | None
    verdict: str | None  # None: não se aplica à linha


@dataclass(frozen=True)
class Row:
    name: str
    n: int
    metrics: tuple[Metric, ...]
    n_insufficient: bool
    verdict: str
    judge_note: str  # "", "juiz inválido" ou "rótulos do Rafa"


@dataclass(frozen=True)
class Report:
    rows: tuple[Row, ...]
    overall: str
    canary_findings: int
    agreement: Agreement | None
    labels_used: bool
    code_fix: tuple[int, int]
    judge_errors: dict[str, list[str]]
    models: dict[str, str]
    judge_models: list[str]
    unmeasured: tuple[str, ...]
    n_min: int


@dataclass(frozen=True)
class _Entry:
    useful: bool
    cause: bool | None  # None: caso sem evidência esperada, fora do denominador
    wrong_high: bool
    insufficient: bool


def _meta(run: Path, name: str) -> dict[str, str]:
    return json.loads((run / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _load(run: Path, truths: dict[str, Truth]) -> tuple[dict[str, RunResult], dict[str, Verdict]]:
    results = {r.case_id: r for r in read_jsonl(run / "results.jsonl", RunResult)}
    verdicts = {v.case_id: v for v in read_jsonl(run / "verdicts.jsonl", Verdict)}
    for cid in results.keys() | verdicts.keys():
        if cid not in truths:
            raise ValueError(f"case_id {cid} de {run} não existe no conjunto")
    missing = sorted(results.keys() - verdicts.keys())
    if missing:
        raise ValueError(f"{run}: resultados sem veredicto (rode judge): {', '.join(missing)}")
    return results, verdicts


def _labels(
    review: tuple[Path, Path], run: Path, judged: set[str], truths: dict[str, Truth]
) -> dict[str, tuple[bool, bool | None]] | None:
    csv_path, key_path = review
    key: dict[str, dict[str, str]] = json.loads(key_path.read_text(encoding="utf-8"))
    out: dict[str, tuple[bool, bool | None]] = {}
    header = False
    for line, row in _records(csv_path):
        if not header:
            header = True
            continue
        k = key.get(row[0])
        if k is None or Path(k["run"]).resolve() != run.resolve() or k["case_id"] not in judged:
            continue
        cause_cell = row[7]
        cid = k["case_id"]
        cause = (
            None if cause_cell.strip() == NO_VALUE else _parse(cause_cell, line, "cause_in_top3")
        )
        if cause is None and not truths[cid].expected_not_enough_evidence:
            raise ValueError(f"linha {line}: cause_in_top3 sem valor num caso com evidência")
        out[cid] = (_parse(row[6], line, "useful"), cause)
    return out if judged <= out.keys() else None


def _row(
    name: str,
    entries: list[_Entry],
    latency: float | None,
    canaries: int,
    gates: Gates,
    note: str,
    judge_ok: bool,
) -> Row:
    n = len(entries)
    causes = [e.cause for e in entries if e.cause is not None]
    counts = {
        "useful": (sum(e.useful for e in entries), n),
        "cause_in_top3": (sum(causes), len(causes)),
        "wrong_high_confidence": (sum(e.wrong_high for e in entries), n),
        "insufficient_data": (sum(e.insufficient for e in entries), n),
    }
    metrics: list[Metric] = []
    for m in METRICS:
        g = gates.metrics[m]
        if m in counts:
            hits, den = counts[m]
            val = Fraction(hits, den) if den else None
            metrics.append(
                Metric(m, hits, den, val, verdict(g, val) if val is not None else REPEAT)
            )
        elif m == "canaries":
            metrics.append(
                Metric(m, None, None, Fraction(canaries), verdict(g, Fraction(canaries)))
            )
        else:
            lat = None if latency is None else Fraction(latency)
            metrics.append(Metric(m, None, None, lat, None if lat is None else verdict(g, lat)))
    verdicts = {m.verdict for m in metrics}
    n_insufficient = n < gates.n_min
    if NO_GO in verdicts:
        final = NO_GO
    elif verdicts - {GO, None} or n_insufficient or not judge_ok:
        final = REPEAT
    else:
        final = GO
    return Row(name, n, tuple(metrics), n_insufficient, final, note)


def compute(
    local_run: Path,
    retry_run: Path | None,
    set_dir: Path,
    agreement: Agreement | None,
    gates: Path,
    review: tuple[Path, Path] | None = None,
) -> Report:
    """Calcula o relatório do G-P1.

    `review` é o par (CSV preenchido, chave) da auditoria cega. Com `agreement` inválido e o CSV
    cobrindo todos os casos julgados da rodada local, os rótulos do Rafa (útil e causa no top 3)
    substituem os do juiz na linha local e nos casos locais da linha combinada.
    """
    g = load_gates(gates)
    truths = {t.case_id: t for t in read_jsonl(set_dir / "truth.jsonl", Truth)}
    cases = {c.case_id for c in read_jsonl(set_dir / "cases.jsonl", Case)}
    if cases != truths.keys():
        raise ValueError("cases.jsonl e truth.jsonl do conjunto não coincidem")
    lres, lver = _load(local_run, truths)
    rres, rver = _load(retry_run, truths) if retry_run else ({}, {})
    canaries = len(scan_run(local_run)) + (len(scan_run(retry_run)) if retry_run else 0)
    judged = {c for c, v in lver.items() if not v.judge_error}

    labels = None
    if review and agreement is not None and not agreement.valid:
        labels = _labels(review, local_run, judged, truths)
    judge_ok = agreement is not None and (agreement.valid or labels is not None)

    def entry(res: RunResult, ver: Verdict, lab: tuple[bool, bool | None] | None) -> _Entry:
        t = truths[res.case_id]
        cause = None if t.expected_not_enough_evidence else bool(ver.cause_in_top3)
        useful = ver.useful
        if lab is not None:
            useful, cause = lab[0], (None if t.expected_not_enough_evidence else lab[1])
        return _Entry(
            useful,
            cause,
            ver.wrong_high_confidence,
            res.recommendation.get("not_enough_evidence") is True,
        )

    local = [entry(lres[c], lver[c], (labels.get(c) if labels else None)) for c in sorted(judged)]
    comb_ids = sorted(
        {c for c in judged if c not in rres} | {c for c, v in rver.items() if not v.judge_error}
    )
    combined = [
        entry(rres[c], rver[c], None)
        if c in rres
        else entry(lres[c], lver[c], (labels.get(c) if labels else None))
        for c in comb_ids
    ]
    latency = statistics.median(r.latency_s for r in lres.values()) if lres else None
    inv = "" if agreement is None or agreement.valid else "juiz inválido"
    note = "rótulos do Rafa" if labels is not None else inv
    rows = [_row("local", local, latency, canaries, g, note, judge_ok)]
    if retry_run:
        rows.append(_row("local + Gemma", combined, None, canaries, g, note, judge_ok))
    nee_false = [t for t in truths.values() if not t.expected_not_enough_evidence]
    models = {"local": _meta(local_run, "meta.json")["model"]}
    judge_models = {_meta(local_run, "judge-meta.json")["judge_model"]}
    if retry_run:
        models["retry"] = _meta(retry_run, "meta.json")["model"]
        judge_models.add(_meta(retry_run, "judge-meta.json")["judge_model"])
    errors = {"local": sorted(c for c, v in lver.items() if v.judge_error)}
    if retry_run:
        errors["retry"] = sorted(c for c, v in rver.items() if v.judge_error)
    unmeasured = ["Baseline de MTTI (sem medição de tempo humano).", "Injeção real (D-35)."]
    if not models["local"].startswith("qwen3"):
        unmeasured.append("`qwen3:4b` local (a rodada local não usou qwen3).")
    overall = (
        NO_GO
        if canaries or any(r.verdict == NO_GO for r in rows)
        else GO
        if all(r.verdict == GO for r in rows)
        else REPEAT
    )
    return Report(
        tuple(rows),
        overall,
        canaries,
        agreement,
        labels is not None,
        (sum(t.code_fix for t in nee_false), len(nee_false)),
        errors,
        models,
        sorted(judge_models),
        tuple(unmeasured),
        g.n_min,
    )


def _fmt(m: Metric) -> str:
    if m.value is None:
        return "n/d"
    if m.name == "canaries":
        text = str(int(m.value))
    elif m.name == "latency_median_s":
        text = f"{float(m.value):.1f}"
    else:
        text = f"{float(m.value):.3f} ({m.hits}/{m.den})"
    return f"{text} {m.verdict}" if m.verdict else text


def render(report: Report) -> str:
    out = [
        "# Relatório do replay (G-P1)",
        "",
        f"**Veredicto geral: {report.overall}**",
        "",
        "## Métricas",
        "",
    ]
    for r in report.rows:
        flags = [f for f in (r.judge_note, "n insuficiente" if r.n_insufficient else "") if f]
        extra = f" ({'; '.join(flags)})" if flags else ""
        out += [f"### {r.name}: {r.verdict}{extra}", "", f"n = {r.n} (mínimo {report.n_min})", ""]
        out += ["| Métrica | Valor e veredicto |", "|---|---|"]
        out += [f"| {LABELS[m.name]} | {_fmt(m)} |" for m in r.metrics]
        out.append("")
    out += [f"Achados de canário (soma dos runs): {report.canary_findings}", ""]
    out += ["## Juiz", "", f"Modelos: {', '.join(report.judge_models)}"]
    a = report.agreement
    if a is None:
        out.append("Concordância: não medida (juiz sem validação).")
    else:
        out.append(
            f"Concordância (n={a.n}): útil {a.useful:.2f}, causa no top 3 {a.cause_in_top3:.2f};"
            f" {'válido' if a.valid else 'inválido'}."
        )
    if report.labels_used:
        out.append("Rótulos do Rafa substituem os do juiz na rodada local.")
    out += ["", "## Modelos testados", ""]
    out += [f"- {k}: {v}" for k, v in report.models.items()]
    hits, den = report.code_fix
    out += ["", "## Correção em código (Q-09)", ""]
    out.append(f"code_fix entre casos com gabarito de causa: {hits}/{den}")
    out += ["", "## Casos com erro do juiz (fora dos denominadores)", ""]
    for k, ids in report.judge_errors.items():
        out.append(f"- {k}: {', '.join(ids) if ids else 'nenhum'}")
    out += ["", "## Não medido", ""]
    out += [f"- {u}" for u in report.unmeasured]
    return "\n".join(out) + "\n"
