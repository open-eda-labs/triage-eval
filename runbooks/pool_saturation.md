# Runbook: pool_saturation

Regra de alerta: `demo-pool-saturation`. Dono: plantão do laboratório (fictício, dados sintéticos).

## Sintoma

Pool de conexões HikariCP acima de 90% de uso.

## Consultas de evidência

- `prometheus/hikari-active-connections`: Conexões ativas do pool HikariCP
- `prometheus/hikari-pending-threads`: Threads aguardando conexão no pool
- `prometheus/http-request-rate`: Taxa de requisições por segundo
- `loki/connection-timeout-logs`: Logs de timeout ao obter conexão
- `db/slow-query-stats`: Consultas mais lentas no banco
- `db/open-connections-by-client`: Conexões abertas por cliente

## Causas prováveis e ação esperada

- `connection_leak`: conexões ociosas que nunca voltam ao pool. Ação esperada: `review_pr ou restart_component`.
- `slow_queries`: consultas lentas prendendo conexões. Ação esperada: `review_pr ou investigate`.
- `traffic_spike`: pico de tráfego. Ação esperada: `scale_resource`.
- `pool_undersized`: pool pequeno para a carga habitual. Ação esperada: `scale_resource`.

## Como decidir

A causa sai da combinação de 2 a 4 evidências, nunca de uma só. Se as consultas
voltarem vazias ou normais, não há evidência suficiente: investigar ou escalar
para o plantão do laboratório, sem afirmar causa. O agente nunca faz merge;
escrita só como branch e PR draft.
