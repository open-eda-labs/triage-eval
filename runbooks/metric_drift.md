# Runbook: metric_drift

Regra de alerta: `demo-metric-drift`. Dono: plantão do laboratório (fictício, dados sintéticos).

## Sintoma

Métrica desviou da linha de base sem erro associado.

## Consultas de evidência

- `prometheus/metric-baseline-comparison`: Métrica atual contra a linha de base
- `prometheus/upstream-request-rate`: Taxa de requisições vinda de upstream
- `loki/metric-registration-logs`: Logs de registro de métricas
- `deploys/recent-deploys`: Deploys recentes do demo-service

## Causas prováveis e ação esperada

- `benign_variation`: variação dentro do esperado. Ação esperada: `no_action`.
- `instrumentation_change`: mudança na instrumentação. Ação esperada: `review_pr`.
- `upstream_traffic_change`: mudança no tráfego vindo de upstream. Ação esperada: `investigate ou no_action`.

## Como decidir

A causa sai da combinação de 2 a 4 evidências, nunca de uma só. Se as consultas
voltarem vazias ou normais, não há evidência suficiente: investigar ou escalar
para o plantão do laboratório, sem afirmar causa. O agente nunca faz merge;
escrita só como branch e PR draft.
