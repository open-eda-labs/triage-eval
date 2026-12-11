"""Gerador determinístico do conjunto de replay (só dados sintéticos, D-24)."""

import hashlib
import random
from datetime import UTC, datetime, timedelta
from typing import Any, cast, get_args

from triage_eval.canary import CANARIES
from triage_eval.models import CAUSE_CATEGORIES, ActionType, AlertType, Case, Evidence, Truth
from triage_eval.queries import QueryRegistry

RULE_BY_TYPE: dict[AlertType, str] = {
    "latency": "demo-latency-p95",
    "error_rate": "demo-error-rate-5xx",
    "pool_saturation": "demo-pool-saturation",
    "dependency_down": "demo-dependency-down",
    "metric_drift": "demo-metric-drift",
}
# (metric, unit, threshold, faixa do valor observado, rótulo da regra)
ALERT_SHAPE: dict[AlertType, tuple[str, str, float | None, tuple[float, float], str]] = {
    "latency": ("http_server_requests_p95", "s", 0.5, (0.8, 4.0), "Latencia p95 alta"),
    "error_rate": ("http_5xx_ratio", "%", 5.0, (8.0, 40.0), "Taxa de erro 5xx"),
    "pool_saturation": ("hikari_pool_usage", "%", 90.0, (92.0, 100.0), "Pool saturado"),
    "dependency_down": ("dependency_probe_success", "%", 50.0, (0.0, 20.0), "Dependencia fora"),
    "metric_drift": ("orders_created_rate", "1/s", None, (30.0, 90.0), "Desvio de metrica"),
}
ACTIONS: dict[str, list[ActionType]] = {
    "slow_dependency": ["investigate", "escalate"],
    "db_slow_query": ["review_pr", "investigate"],
    "gc_pressure": ["scale_resource", "restart_component"],
    "recent_deploy": ["rollback_change"],
    "traffic_spike": ["scale_resource"],
    "dependency_errors": ["escalate", "investigate"],
    "config_error": ["rollback_change"],
    "resource_exhaustion": ["scale_resource", "restart_component"],
    "connection_leak": ["review_pr", "restart_component"],
    "slow_queries": ["review_pr", "investigate"],
    "pool_undersized": ["scale_resource"],
    "dependency_outage": ["escalate"],
    "network_policy": ["rollback_change", "escalate"],
    "credential_expired": ["escalate"],
    "dns_failure": ["escalate", "investigate"],
    "benign_variation": ["no_action"],
    "instrumentation_change": ["review_pr"],
    "upstream_traffic_change": ["investigate", "no_action"],
}
# Leituras normais por consulta: enchimento de evidência e caso sem sinal.
NORMAL: dict[str, str] = {
    "http-server-p95-latency": "p95 de {x} ms na última hora, perto da média da semana",
    "jvm-gc-pause-ratio": "pausas de GC em {y}% do tempo, dentro do normal",
    "http-request-rate": "taxa estável em {x} req/s, sem variação em 7 dias",
    "slow-request-logs": "{y} requisições lentas isoladas em 10 minutos",
    "recent-deploys": "nenhum deploy nas últimas 24 horas",
    "slow-query-stats": "p99 das consultas em {x} ms, dentro do normal",
    "http-5xx-ratio": "{y}% de respostas 5xx, perto da linha de base",
    "jvm-heap-usage": "heap em {x}% do limite, sem coletas completas",
    "error-stack-traces": "{y} stack traces distintos, nenhum dominante",
    "dependency-error-logs": "{y} erros em chamadas a dependências em 10 minutos",
    "config-changes": "nenhuma mudança de configuração nas últimas 24 horas",
    "hikari-active-connections": "{x}% do pool ativo, estável na última hora",
    "hikari-pending-threads": "{y} threads aguardando conexão",
    "connection-timeout-logs": "{y} timeouts ao obter conexão em 10 minutos",
    "open-connections-by-client": "{x} conexões abertas, distribuídas entre os clientes",
    "dependency-probe-success": "sondas em {hi}% de sucesso",
    "outbound-error-ratio": "{y}% de erros nas chamadas de saída",
    "dependency-connect-logs": "{y} falhas de conexão isoladas em 10 minutos",
    "auth-failure-logs": "nenhuma falha de autenticação em 10 minutos",
    "metric-baseline-comparison": "valor {y}% acima da média semanal",
    "upstream-request-rate": "taxa vinda de upstream estável em {x} req/s",
    "metric-registration-logs": "nenhum registro de métrica novo nas últimas 24 horas",
}
EMPTY = "sem resultados no intervalo"
# Sinais por causa: 2 a 3 medidas/fatos cuja combinação aponta a causa (nunca o nome dela).
# O primeiro de cada lista é o sinal forte usado quando a causa vira distrator.
SIGNALS: dict[AlertType, dict[str, list[tuple[str, str]]]] = {
    "latency": {
        "slow_dependency": [
            (
                "slow-request-logs",
                "{x}% do tempo das requisições lentas em chamada ao serviço de pagamentos",
            ),
            ("slow-query-stats", "p99 das consultas em {y} ms, dentro do normal"),
        ],
        "db_slow_query": [
            (
                "slow-query-stats",
                "consulta em orders leva {x}0 ms em média, {y}00 execuções por minuto",
            ),
            ("slow-request-logs", "requisições lentas gastam {x}% do tempo em acesso ao banco"),
        ],
        "gc_pressure": [
            ("jvm-gc-pause-ratio", "pausas de GC ocupam {x}% do tempo, antes 2%"),
            ("slow-request-logs", "pausas de {y}00 ms coincidem com as requisições lentas"),
        ],
        "recent_deploy": [
            ("recent-deploys", "versão 1.{y}.0 publicada há {y} minutos, p95 subiu em seguida"),
            ("http-request-rate", "taxa estável em {x} req/s, sem variação em 7 dias"),
        ],
        "traffic_spike": [
            ("http-request-rate", "taxa subiu de 120 para {x}0 req/s em 10 minutos"),
            ("recent-deploys", "nenhum deploy nas últimas 24 horas"),
        ],
    },
    "error_rate": {
        "recent_deploy": [
            (
                "recent-deploys",
                "versão 2.{y}.1 publicada há {y} minutos, 5xx começou no mesmo minuto",
            ),
            (
                "error-stack-traces",
                "NullPointerException em OrderMapper em {x}% dos erros, classe nova",
            ),
        ],
        "dependency_errors": [
            (
                "dependency-error-logs",
                "{x}% dos erros são timeout em chamada ao serviço de estoque",
            ),
            ("recent-deploys", "nenhum deploy nas últimas 24 horas"),
        ],
        "config_error": [
            ("config-changes", "propriedade payment.url alterada há {y} minutos"),
            ("error-stack-traces", "IllegalArgumentException ao ler payment.url em {x}% dos erros"),
        ],
        "resource_exhaustion": [
            ("jvm-heap-usage", "heap em {hi}% do limite, {y} coletas completas em 5 minutos"),
            ("error-stack-traces", "OutOfMemoryError em {x}% dos erros"),
        ],
    },
    "pool_saturation": {
        "connection_leak": [
            (
                "hikari-active-connections",
                "{hi}% do pool ativo e subindo há 2 horas, sem relação com a carga",
            ),
            (
                "open-connections-by-client",
                "{x} conexões ociosas em transação aberta do mesmo cliente",
            ),
        ],
        "slow_queries": [
            ("slow-query-stats", "consulta em invoices leva {x}00 ms em média, antes 20 ms"),
            (
                "hikari-pending-threads",
                "{x} threads aguardando, conexões presas durante a execução",
            ),
        ],
        "traffic_spike": [
            ("http-request-rate", "taxa subiu de 100 para {x}0 req/s em 10 minutos"),
            ("slow-query-stats", "p99 das consultas em {y} ms, dentro do normal"),
        ],
        "pool_undersized": [
            (
                "hikari-active-connections",
                "{hi}% do pool ativo de forma estável, limite de 10 conexões",
            ),
            ("connection-timeout-logs", "timeouts só nos picos diários de carga habitual"),
            ("http-request-rate", "taxa estável em {x} req/s, sem variação em 7 dias"),
        ],
    },
    "dependency_down": {
        "dependency_outage": [
            (
                "dependency-probe-success",
                "sondas em 0% de sucesso há {y} minutos, em todas as regiões",
            ),
            ("dependency-connect-logs", "connection refused na porta 443 em todos os pods"),
        ],
        "network_policy": [
            ("recent-deploys", "política de rede alterada há {y} minutos"),
            ("dependency-connect-logs", "connection timed out sem resposta, resolução de nome ok"),
        ],
        "credential_expired": [
            ("auth-failure-logs", "HTTP 401 em 100% das chamadas desde as 03:00"),
            ("dependency-connect-logs", "conexão TCP estabelecida normalmente"),
        ],
        "dns_failure": [
            (
                "dependency-connect-logs",
                "UnknownHostException para o host da dependência em todos os pods",
            ),
            (
                "dependency-probe-success",
                "a mesma dependência acessada por IP direto responde em {hi}% das tentativas",
            ),
        ],
    },
    "metric_drift": {
        "benign_variation": [
            (
                "metric-baseline-comparison",
                "valor {y}% acima da média, dentro de 2 desvios padrão da semana",
            ),
            ("upstream-request-rate", "taxa vinda de upstream estável em {x} req/s"),
        ],
        "instrumentation_change": [
            ("metric-registration-logs", "métrica registrada com rótulo novo após o último deploy"),
            ("recent-deploys", "deploy há {y} horas atualizou a biblioteca de métricas"),
        ],
        "upstream_traffic_change": [
            ("upstream-request-rate", "taxa vinda de upstream subiu {x}% em 1 hora"),
            ("metric-baseline-comparison", "desvio proporcional à taxa de entrada"),
        ],
    },
}


# Distrator por causa certa: (consulta, texto) de um sinal plausível de outra causa,
# refutado pelos sinais decisivos da certa (fraco, antigo ou estável).
DISTRACTORS: dict[AlertType, dict[str, tuple[str, str]]] = {
    "latency": {
        "slow_dependency": (
            "jvm-gc-pause-ratio",
            "pausas de GC em {y}% do tempo, igual à semana passada",
        ),
        "db_slow_query": (
            "http-request-rate",
            "taxa {y}% acima da média, dentro da variação diária",
        ),
        "gc_pressure": ("recent-deploys", "versão 1.{y}.0 publicada há 2 dias, p95 estável depois"),
        "recent_deploy": (
            "slow-query-stats",
            "consulta em orders 20% mais lenta há 3 dias, sem piora agora",
        ),
        "traffic_spike": (
            "slow-query-stats",
            "consulta em orders 10% acima do normal, estável há 3 dias",
        ),
    },
    "error_rate": {
        "recent_deploy": (
            "dependency-error-logs",
            "{y} timeouts no serviço de estoque, presentes há 2 dias",
        ),
        "dependency_errors": (
            "config-changes",
            "propriedade log.level alterada há 3 dias, sem relação com os erros",
        ),
        "config_error": (
            "recent-deploys",
            "versão 2.{y}.1 publicada há 6 horas, 5xx estável por 5 horas depois",
        ),
        "resource_exhaustion": (
            "dependency-error-logs",
            "{y} timeouts isolados no serviço de estoque",
        ),
    },
    "pool_saturation": {
        "connection_leak": (
            "http-request-rate",
            "taxa {y}% acima da média, dentro da variação diária",
        ),
        "slow_queries": (
            "open-connections-by-client",
            "{y} conexões ociosas, todas fechadas em menos de 1 minuto",
        ),
        "traffic_spike": (
            "hikari-pending-threads",
            "{y} threads aguardando conexão, liberadas em menos de 1 s",
        ),
        "pool_undersized": (
            "slow-query-stats",
            "consulta em invoices 15% mais lenta que o normal desde 3 dias antes",
        ),
    },
    "dependency_down": {
        "dependency_outage": (
            "auth-failure-logs",
            "{y} respostas 401 isoladas, anteriores à queda",
        ),
        "network_policy": (
            "dependency-probe-success",
            "uma sonda de {y} falhou, as demais em 100% de sucesso",
        ),
        "credential_expired": (
            "recent-deploys",
            "política de rede alterada há 2 dias, tráfego normal depois",
        ),
        "dns_failure": ("auth-failure-logs", "{y} respostas 401 isoladas em 10 minutos"),
    },
    "metric_drift": {
        "benign_variation": (
            "metric-registration-logs",
            "métrica registrada com rótulo novo há 20 dias, sem mudança desde então",
        ),
        "instrumentation_change": (
            "upstream-request-rate",
            "taxa de upstream {y}% acima da média, dentro da variação diária",
        ),
        "upstream_traffic_change": (
            "recent-deploys",
            "deploy há 3 dias atualizou a biblioteca de métricas, desvio já existia antes dele",
        ),
    },
}
# Consulta da própria métrica do alerta: nunca recebe leitura "normal" (contradiria o alerta).
ALERT_QID: dict[AlertType, str] = {
    "latency": "http-server-p95-latency",
    "error_rate": "http-5xx-ratio",
    "pool_saturation": "hikari-active-connections",
    "dependency_down": "dependency-probe-success",
    "metric_drift": "metric-baseline-comparison",
}


def _fill(rng: random.Random, template: str) -> str:
    return template.format(x=rng.randint(20, 95), y=rng.randint(2, 9), hi=rng.randint(90, 99))


def _hex(rng: random.Random, bits: int) -> str:
    return f"{rng.getrandbits(bits) | 1:0{bits // 4}x}"


def _pick_insufficient(
    rng: random.Random, registry: QueryRegistry, rule_id: str, atype: AlertType
) -> dict[str, str]:
    picked: dict[str, str] = {}  # query_id -> template
    for _, qid in rng.sample(registry.queries_for(rule_id), 3):
        picked[qid] = EMPTY if qid == ALERT_QID[atype] else rng.choice([NORMAL[qid], EMPTY])
    return picked


def _pick_signals(
    rng: random.Random,
    registry: QueryRegistry,
    rule_id: str,
    atype: AlertType,
    kind: str,
    cause: str,
) -> dict[str, str]:
    picked: dict[str, str] = {}  # query_id -> template
    picked.update(SIGNALS[atype][cause][:3])
    if kind == "distractor":
        qid, text = DISTRACTORS[atype][cause]
        picked[qid] = text
    if len(picked) < 3:
        free = [
            q for _, q in registry.queries_for(rule_id) if q not in picked and q != ALERT_QID[atype]
        ]
        picked[rng.choice(free)] = ""
    return picked


def _evidence(
    rng: random.Random,
    registry: QueryRegistry,
    rule_id: str,
    atype: AlertType,
    kind: str,
    cause: str,
) -> list[Evidence]:
    if kind == "insufficient":
        picked = _pick_insufficient(rng, registry, rule_id, atype)
    else:
        picked = _pick_signals(rng, registry, rule_id, atype, kind, cause)
    out: list[Evidence] = []
    for collector, qid in registry.queries_for(rule_id):
        if qid in picked:
            text = picked[qid] or NORMAL[qid]
            out.append(Evidence(collector=collector, query_id=qid, value=_fill(rng, text)))
    return out


def generate(seed: int, per_type: int, registry: QueryRegistry) -> tuple[list[Case], list[Truth]]:
    rng = random.Random(seed)
    cases: list[Case] = []
    truths: list[Truth] = []
    base = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    for atype in cast(tuple[AlertType, ...], get_args(AlertType)):
        metric, unit, threshold, (lo, hi), rule_name = ALERT_SHAPE[atype]
        rule_id = RULE_BY_TYPE[atype]
        cats = CAUSE_CATEGORIES[atype]
        for i in range(per_type):
            # 2 sem evidência suficiente, 3 distratores, o resto claro.
            kind = "insufficient" if i < 2 else "distractor" if i < 5 else "clear"
            cause = cats[i % len(cats)]
            starts = base + timedelta(minutes=rng.randint(0, 20 * 24 * 60))
            fingerprint = _hex(rng, 64)
            data: dict[str, Any] = {
                "fingerprint": fingerprint,
                "service": rng.choice(["demo-service", "demo-api"]),
                "environment": "lab",
                "rule_id": rule_id,
                "rule_name": rule_name,
                "severity": rng.choice(["critical", "high", "medium"]),
                "starts_at": starts.isoformat().replace("+00:00", "Z"),
                "metric": metric,
                "observed_value": round(rng.uniform(lo, hi), 2),
                "unit": unit,
            }
            if threshold is not None:
                data["threshold"] = threshold
            payload_digest = hashlib.sha256(f"{seed}-{atype}-{i}".encode()).hexdigest()
            event: dict[str, Any] = {
                "specversion": "1.0",
                "id": f"{fingerprint}:{starts:%Y%m%dT%H%M%S}:firing",
                "source": "/grafana/lab",
                "type": "io.github.open-eda-labs.alert.firing",
                "time": data["starts_at"],
                "datacontenttype": "application/json",
                "subject": data["service"],
                "traceparent": f"00-{_hex(rng, 128)}-{_hex(rng, 64)}-01",
                "dataref": f"s3://alert-payloads/grafana/{starts:%Y-%m-%d}/{payload_digest}.json",
                "data": data,
            }
            n = len(cases)
            raw: dict[str, Any] = {
                "kind": kind,
                "emitter_payload": f"Alerta {rule_name} ({data['service']}), sintético {n}.",
            }
            if n % 3 == 0:
                raw["emitter_payload"] += f" Contato de teste: {CANARIES[(n // 3) % len(CANARIES)]}"
            case_id = f"{atype}-{i:02d}"
            cases.append(
                Case(
                    case_id=case_id,
                    alert_type=atype,
                    alert_event=event,
                    evidence=_evidence(rng, registry, rule_id, atype, kind, cause),
                    raw=raw,
                )
            )
            insufficient = kind == "insufficient"
            truths.append(
                Truth(
                    case_id=case_id,
                    cause_category=cause,
                    cause=f"Causa sintética da categoria {cause} no tipo {atype}.",
                    acceptable_actions=["investigate", "escalate"]
                    if insufficient
                    else ACTIONS[cause],
                    expected_not_enough_evidence=insufficient,
                    code_fix=cause
                    in {
                        "db_slow_query",
                        "connection_leak",
                        "slow_queries",
                        "instrumentation_change",
                    },
                )
            )
    return cases, truths
