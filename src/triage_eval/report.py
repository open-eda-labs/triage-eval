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
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from triage_eval.audit import NO_VALUE, Agreement, _parse, _records
from triage_eval.canary import scan_run
from triage_eval.jsonl import read_jsonl
from triage_eval.models import Case, RunResult, Truth, Verdict

GO, NO_GO, REPEAT = "Go", "No-Go", "repetir"
JUDGE_IDENTITY = ("judge_model", "rubric_sha256")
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
    try:
        return Gates.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as e:
        raise ValueError(
            f"arquivo de limiares ausente ou inválido: {path} ({type(e).__name__})"
        ) from None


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
    note: str = ""


@dataclass(frozen=True)
class Row:
    name: str
    n: int
    metrics: tuple[Metric, ...]
    n_insufficient: bool
    verdict: str
    judge_note: str  # "", "juiz inválido" ou "rótulos do Rafa"
    decision: bool = False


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
    judge_problem: str = ""  # por que um juiz com concordância válida foi tratado como inválido


@dataclass(frozen=True)
class _Entry:
    useful: bool
    cause: bool | None  # None: caso sem evidência esperada, fora do denominador
    wrong_high: bool
    insufficient: bool


def _meta(run: Path, name: str) -> dict[str, str]:
    try:
        return json.loads((run / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    except (OSError, json.JSONDecodeError):
        raise ValueError(f"arquivo ausente ou inválido: {run / name}") from None


def _run_meta(run: Path, set_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    meta, jmeta = _meta(run, "meta.json"), _meta(run, "judge-meta.json")
    if meta.get("set_version") != set_dir.name:
        raise ValueError(
            f"a rodada {run} é do conjunto {meta.get('set_version')}, não {set_dir.name}"
        )
    if meta.get("api_model") is not None and meta.get("api_model") == jmeta.get("judge_model"):
        raise ValueError(f"o juiz de {run} é o mesmo modelo testado ({meta['api_model']})")
    return meta, jmeta


def _key(path: Path) -> dict[str, dict[str, str]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    except (OSError, json.JSONDecodeError):
        raise ValueError(f"chave da auditoria ausente ou inválida: {path}") from None


def _audit_problem(review: tuple[Path, Path], expected: set[Path]) -> str:
    """Vazio se a chave e as linhas auditadas cobrem exatamente as rodadas do relatório."""
    csv_path, key_path = review
    key = _key(key_path)
    ids = {row[0] for _, row in _records(csv_path)}  # o cabeçalho não está na chave
    try:
        named = {Path(k["run"]).resolve() for k in key.values()}
        audited = {Path(key[i]["run"]).resolve() for i in ids if i in key}
    except (KeyError, TypeError):
        raise ValueError(f"chave da auditoria malformada: {key_path}") from None
    if named != expected or audited != expected:
        return "a auditoria não cobre exatamente as rodadas do relatório"
    return ""


def _read[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    try:
        return read_jsonl(path, model)
    except OSError:
        raise ValueError(f"arquivo ausente: {path}") from None


def _load(run: Path, truths: dict[str, Truth]) -> tuple[dict[str, RunResult], dict[str, Verdict]]:
    results = {r.case_id: r for r in _read(run / "results.jsonl", RunResult)}
    verdicts = {v.case_id: v for v in _read(run / "verdicts.jsonl", Verdict)}
    for cid in results.keys() | verdicts.keys():
        if cid not in truths:
            raise ValueError(f"case_id {cid} de {run} não existe no conjunto")
    missing = sorted(results.keys() - verdicts.keys())
    if missing:
        raise ValueError(f"{run}: resultados sem veredicto (rode judge): {', '.join(missing)}")
    return results, verdicts


def _key_target(k: dict[str, str], review_id: str) -> tuple[str, str]:
    try:
        return k["run"], k["case_id"]
    except (KeyError, TypeError):
        raise ValueError(f"chave da auditoria malformada: {review_id}") from None


def _label_of(row: list[str], line: int, truth: Truth) -> tuple[bool, bool | None]:
    cause_cell = row[7]
    cause = None if cause_cell.strip() == NO_VALUE else _parse(cause_cell, line, "cause_in_top3")
    if cause is None and not truth.expected_not_enough_evidence:
        raise ValueError(f"linha {line}: cause_in_top3 sem valor num caso com evidência")
    return _parse(row[6], line, "useful"), cause


Labels = dict[str, tuple[bool, bool | None]]


def _labels(
    review: tuple[Path, Path], run: Path, judged: set[str], truths: dict[str, Truth]
) -> Labels | None:
    csv_path, key_path = review
    key = _key(key_path)
    out: Labels = {}
    for line, row in _records(csv_path):
        k = key.get(row[0])  # o cabeçalho não está na chave: cai no continue
        if k is None:
            continue
        k_run, cid = _key_target(k, row[0])
        if Path(k_run).resolve() != run.resolve() or cid not in judged:
            continue
        out[cid] = _label_of(row, line, truths[cid])
    return out if judged <= out.keys() else None


@dataclass(frozen=True)
class _Run:
    role: str  # "local" ou "retry"
    path: Path
    results: dict[str, RunResult]
    verdicts: dict[str, Verdict]
    meta: dict[str, str]
    judge_meta: dict[str, str]

    @property
    def judged(self) -> set[str]:
        return {c for c, v in self.verdicts.items() if not v.judge_error}

    @property
    def errors(self) -> list[str]:
        return sorted(c for c, v in self.verdicts.items() if v.judge_error)


@dataclass(frozen=True)
class _Side:
    run: _Run
    labels: Labels | None  # rótulos do Rafa que cobrem a rodada inteira; None: usa o juiz

    @property
    def used(self) -> bool:
        return self.labels is not None

    def entry(self, cid: str, truths: dict[str, Truth]) -> _Entry:
        res, ver = self.run.results[cid], self.run.verdicts[cid]
        no_evidence = truths[cid].expected_not_enough_evidence
        useful, cause = ver.useful, None if no_evidence else bool(ver.cause_in_top3)
        lab = self.labels.get(cid) if self.labels else None
        if lab is not None:
            useful, cause = lab[0], (None if no_evidence else lab[1])
        wrong_high = ver.wrong_high_confidence
        return _Entry(
            useful, cause, wrong_high, res.recommendation.get("not_enough_evidence") is True
        )


@dataclass(frozen=True)
class _Ctx:
    gates: Gates
    truths: dict[str, Truth]
    canaries: int
    invalid: bool  # juiz sem validade: só rótulos do Rafa podem substituí-lo
    has_labels: bool


ROLES = ("local", "retry")


def _read_truths(set_dir: Path) -> dict[str, Truth]:
    truths = {t.case_id: t for t in _read(set_dir / "truth.jsonl", Truth)}
    cases = {c.case_id for c in _read(set_dir / "cases.jsonl", Case)}
    if cases != truths.keys():
        raise ValueError("cases.jsonl e truth.jsonl do conjunto não coincidem")
    return truths


def _load_runs(paths: list[Path], set_dir: Path, truths: dict[str, Truth]) -> list[_Run]:
    loaded = [_load(p, truths) for p in paths]  # primeiro tudo que lê, depois as metas
    metas = [_run_meta(p, set_dir) for p in paths]
    return [_Run(ROLES[i], p, *loaded[i], *metas[i]) for i, p in enumerate(paths)]


def _check_retry_cases(local: _Run, retry: _Run) -> None:
    path = local.path / "retry-cases.txt"
    try:
        allowed = set(path.read_text(encoding="utf-8").split())
    except OSError:
        raise ValueError(f"arquivo ausente: {path}") from None
    if extra := sorted(retry.results.keys() - allowed):
        raise ValueError(
            f"{retry.path} tem casos fora de retry-cases.txt da rodada local: {', '.join(extra)}"
        )


def _judge_problem(
    runs: list[_Run], review: tuple[Path, Path] | None, agreement: Agreement | None
) -> str:
    if len({tuple(r.judge_meta.get(k) for k in JUDGE_IDENTITY) for r in runs}) > 1:
        return "o juiz ou a rubrica diferem entre a rodada local e a refeita"
    if review and agreement is not None and agreement.valid:
        return _audit_problem(review, {r.path.resolve() for r in runs})
    return ""


def _run_labels(
    labels: tuple[Path, Path] | None, invalid: bool, run: _Run, truths: dict[str, Truth]
) -> Labels | None:
    if labels and invalid:
        return _labels(labels, run.path, run.judged, truths)
    return None


def _note(ctx: _Ctx, used: bool, what: str) -> str:
    if used:
        return "rótulos do Rafa"
    if ctx.invalid:
        if ctx.has_labels:
            return f"juiz inválido; rótulos do Rafa não cobrem {what}"
        return "juiz inválido"
    return ""


def _ratio_metric(name: str, hits: int, den: int, gate: MetricGate, cap_wrong: bool) -> Metric:
    val = Fraction(hits, den) if den else None
    v = verdict(gate, val) if val is not None else REPEAT
    mnote = ""
    if name == "wrong_high_confidence" and cap_wrong:
        # só o juiz mede essa métrica; com juiz inválido ela não pode dar Go
        mnote = "juiz; não auditado"
        v = REPEAT if v == GO else v
    return Metric(name, hits, den, val, v, mnote)


def _latency_metric(gate: MetricGate, latency: float | None) -> Metric:
    lat = None if latency is None else Fraction(latency)
    return Metric("latency_median_s", None, None, lat, None if lat is None else verdict(gate, lat))


def _canary_metric(gate: MetricGate, canaries: int) -> Metric:
    value = Fraction(canaries)
    return Metric("canaries", None, None, value, verdict(gate, value))


def _metrics(ctx: _Ctx, entries: list[_Entry], latency: float | None) -> tuple[Metric, ...]:
    n = len(entries)
    causes = [e.cause for e in entries if e.cause is not None]
    counts = {
        "useful": (sum(e.useful for e in entries), n),
        "cause_in_top3": (sum(causes), len(causes)),
        "wrong_high_confidence": (sum(e.wrong_high for e in entries), n),
        "insufficient_data": (sum(e.insufficient for e in entries), n),
    }
    out: list[Metric] = []
    for m in METRICS:
        g = ctx.gates.metrics[m]
        if m in counts:
            out.append(_ratio_metric(m, *counts[m], g, ctx.invalid))
        elif m == "canaries":
            out.append(_canary_metric(g, ctx.canaries))
        else:
            out.append(_latency_metric(g, latency))
    return tuple(out)


def _final(metrics: tuple[Metric, ...], n_insufficient: bool) -> str:
    verdicts = {m.verdict for m in metrics}
    if NO_GO in verdicts:
        return NO_GO
    if verdicts - {GO, None} or n_insufficient:
        return REPEAT
    return GO


def _row(
    ctx: _Ctx, name: str, entries: list[_Entry], latency: float | None, note: str, decision: bool
) -> Row:
    metrics = _metrics(ctx, entries, latency)
    n_insufficient = len(entries) < ctx.gates.n_min
    return Row(
        name, len(entries), metrics, n_insufficient, _final(metrics, n_insufficient), note, decision
    )


def _retry_rows(ctx: _Ctx, local: _Side, retry: _Side) -> list[Row]:
    redone = retry.run.results
    comb_ids = sorted({c for c in local.run.judged if c not in redone} | retry.run.judged)
    combined = [(retry if c in redone else local).entry(c, ctx.truths) for c in comb_ids]
    only_retry = [retry.entry(c, ctx.truths) for c in sorted(retry.run.judged)]
    both = _note(ctx, local.used and retry.used, "os casos refeitos")
    return [
        _row(ctx, "local + Gemma", combined, None, both, True),
        _row(
            ctx,
            "Gemma (casos refeitos)",
            only_retry,
            None,
            _note(ctx, retry.used, "os casos refeitos"),
            False,
        ),
    ]


def _rows(ctx: _Ctx, sides: list[_Side]) -> list[Row]:
    local, *rest = sides
    results = local.run.results
    latency = statistics.median(r.latency_s for r in results.values()) if results else None
    entries = [local.entry(c, ctx.truths) for c in sorted(local.run.judged)]
    note = _note(ctx, local.used, "a rodada local")
    rows = [_row(ctx, "local", entries, latency, note, decision=not rest)]
    if rest:
        rows += _retry_rows(ctx, local, rest[0])
    return rows


def _overall(canaries: int, decision: Row, local: Row) -> str:
    lat_verdict = next(m.verdict for m in local.metrics if m.name == "latency_median_s")
    if canaries or NO_GO in (decision.verdict, lat_verdict):
        return NO_GO
    if decision.verdict == GO and lat_verdict == GO:
        return GO
    return REPEAT


def _unmeasured(local_model: str) -> tuple[str, ...]:
    base = ("Baseline de MTTI (sem medição de tempo humano).", "Injeção real (D-35).")
    if local_model.startswith("qwen3"):
        return base
    return (*base, "`qwen3:4b` local (a rodada local não usou qwen3).")


def _code_fix(truths: dict[str, Truth]) -> tuple[int, int]:
    with_cause = [t for t in truths.values() if not t.expected_not_enough_evidence]
    return sum(t.code_fix for t in with_cause), len(with_cause)


def compute(
    local_run: Path,
    retry_run: Path | None,
    set_dir: Path,
    agreement: Agreement | None,
    gates: Path,
    review: tuple[Path, Path] | None = None,
    labels: tuple[Path, Path] | None = None,
) -> Report:
    """Calcula o relatório do G-P1.

    `review` é o par (CSV, chave) da auditoria de 15 casos: decide a validade e precisa cobrir
    exatamente as rodadas do relatório, com o mesmo juiz e rubrica nelas; senão o juiz vale como
    inválido. `labels` é o par (CSV, chave) da auditoria `--all`: com o juiz inválido e o CSV
    cobrindo todos os casos julgados de uma rodada (local ou refeita), os rótulos do Rafa (útil e
    causa no top 3) substituem os do juiz nessa rodada, sem nunca validar o juiz. Sem cobertura
    de uma rodada, a linha que a usa não pode dar Go. A linha de decisão é "local + Gemma" (ou
    "local" sem retry); latência local e canários são portões globais.
    """
    g = load_gates(gates)
    truths = _read_truths(set_dir)
    runs = _load_runs([local_run, *([retry_run] if retry_run else [])], set_dir, truths)
    if retry_run:
        _check_retry_cases(runs[0], runs[1])
    canaries = sum(len(scan_run(r.path)) for r in runs)
    problem = _judge_problem(runs, review, agreement)
    invalid = not (agreement is not None and agreement.valid and not problem)
    sides = [_Side(r, _run_labels(labels, invalid, r, truths)) for r in runs]
    rows = _rows(_Ctx(g, truths, canaries, invalid, labels is not None), sides)
    return Report(
        tuple(rows),
        _overall(canaries, next(r for r in rows if r.decision), rows[0]),
        canaries,
        agreement,
        sides[0].used,
        _code_fix(truths),
        {r.role: r.errors for r in runs},
        {r.role: r.meta["model"] for r in runs},
        sorted({r.judge_meta["judge_model"] for r in runs}),
        _unmeasured(runs[0].meta["model"]),
        g.n_min,
        problem,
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
    text = f"{text} {m.verdict}" if m.verdict else text
    return f"{text} ({m.note})" if m.note else text


UPPER_BOUND_NOTE = (
    "Atenção: o conjunto refeito é escolhido pelo juiz (saída `failed` ou julgada não "
    "útil), o que a produção não pode fazer. A linha combinada é, portanto, um limite "
    "superior; a linha `local` é o que roda sem o juiz. Latência local e canários valem "
    "como portões globais sobre a linha de decisão."
)


def _row_lines(r: Row, n_min: int) -> list[str]:
    flags = [f for f in (r.judge_note, "n insuficiente" if r.n_insufficient else "") if f]
    extra = f" ({'; '.join(flags)})" if flags else ""
    role = "linha de decisão" if r.decision else "informativa"
    return [
        f"### {r.name}: {r.verdict} [{role}]{extra}",
        "",
        f"n = {r.n} (mínimo {n_min})",
        "",
        "| Métrica | Valor e veredicto |",
        "|---|---|",
        *(f"| {LABELS[m.name]} | {_fmt(m)} |" for m in r.metrics),
        "",
    ]


def _metrics_lines(report: Report) -> list[str]:
    out = ["## Métricas", ""]
    for r in report.rows:
        out += _row_lines(r, report.n_min)
    out += [f"Achados de canário (soma dos runs): {report.canary_findings}", ""]
    if len(report.rows) > 1:
        out += [UPPER_BOUND_NOTE, ""]
    return out


def _agreement_line(a: Agreement | None) -> str:
    if a is None:
        return "Concordância: não medida (juiz sem validação)."
    return (
        f"Concordância (n={a.n}): útil {a.useful:.2f}, causa no top 3 {a.cause_in_top3:.2f};"
        f" {'válido' if a.valid else 'inválido'}."
    )


def _judge_lines(report: Report) -> list[str]:
    out = ["## Juiz", "", f"Modelos: {', '.join(report.judge_models)}"]
    out.append(_agreement_line(report.agreement))
    if report.judge_problem:
        out.append(f"Juiz tratado como inválido: {report.judge_problem}.")
    if report.labels_used:
        out.append("Rótulos do Rafa substituem os do juiz nas rodadas que o CSV cobre por inteiro.")
    return out


def _tail_lines(report: Report) -> list[str]:
    hits, den = report.code_fix
    return [
        *("", "## Modelos testados", ""),
        *(f"- {k}: {v}" for k, v in report.models.items()),
        *("", "## Correção em código (Q-09)", ""),
        f"code_fix entre casos com gabarito de causa: {hits}/{den}",
        *("", "## Casos com erro do juiz (fora dos denominadores)", ""),
        *(
            f"- {k}: {', '.join(ids) if ids else 'nenhum'}"
            for k, ids in report.judge_errors.items()
        ),
        *("", "## Não medido", ""),
        *(f"- {u}" for u in report.unmeasured),
    ]


def render(report: Report) -> str:
    out = [
        "# Relatório do replay (G-P1)",
        "",
        f"**Veredicto geral: {report.overall}**",
        "",
        *_metrics_lines(report),
        *_judge_lines(report),
        *_tail_lines(report),
    ]
    return "\n".join(out) + "\n"
