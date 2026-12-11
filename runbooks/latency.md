# Runbook: latency

Regra de alerta: `demo-latency-p95`. Dono: plantão do laboratório (fictício, dados sintéticos).

## Sintoma

Latência p95 do demo-service acima do limiar (0,5 s).

## Consultas de evidência

- `prometheus/http-server-p95-latency`: Latência p95 das requisições HTTP do demo-service
- `prometheus/jvm-gc-pause-ratio`: Fração de tempo em pausas de GC da JVM
- `prometheus/http-request-rate`: Taxa de requisições por segundo
- `loki/slow-request-logs`: Logs de requisições lentas do demo-service
- `deploys/recent-deploys`: Deploys recentes do demo-service
- `db/slow-query-stats`: Consultas mais lentas no banco

## Causas prováveis e ação esperada

- `slow_dependency`: chamada de saída lenta. Ação esperada: `investigate ou escalate`.
- `db_slow_query`: consulta lenta no banco. Ação esperada: `review_pr ou investigate`.
- `gc_pressure`: pausas de GC longas. Ação esperada: `scale_resource ou restart_component`.
- `recent_deploy`: deploy recente. Ação esperada: `rollback_change`.
- `traffic_spike`: pico de tráfego. Ação esperada: `scale_resource`.

## Como decidir

A causa sai da combinação de 2 a 4 evidências, nunca de uma só. Se as consultas
voltarem vazias ou normais, não há evidência suficiente: investigar ou escalar
para o plantão do laboratório, sem afirmar causa. O agente nunca faz merge;
escrita só como branch e PR draft.
