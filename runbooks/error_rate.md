# Runbook: error_rate

Regra de alerta: `demo-error-rate-5xx`. Dono: plantão do laboratório (fictício, dados sintéticos).

## Sintoma

Proporção de respostas 5xx acima de 5%.

## Consultas de evidência

- `prometheus/http-5xx-ratio`: Proporção de respostas 5xx
- `prometheus/jvm-heap-usage`: Uso de heap da JVM
- `loki/error-stack-traces`: Stack traces de erro recentes
- `loki/dependency-error-logs`: Logs de erro em chamadas a dependências
- `deploys/recent-deploys`: Deploys recentes do demo-service
- `deploys/config-changes`: Mudanças recentes de configuração

## Causas prováveis e ação esperada

- `recent_deploy`: versão nova publicada pouco antes. Ação esperada: `rollback_change`.
- `dependency_errors`: erros em chamadas a dependências. Ação esperada: `escalate ou investigate`.
- `config_error`: mudança de configuração. Ação esperada: `rollback_change`.
- `resource_exhaustion`: heap ou recurso esgotado. Ação esperada: `scale_resource ou restart_component`.

## Como decidir

A causa sai da combinação de 2 a 4 evidências, nunca de uma só. Se as consultas
voltarem vazias ou normais, não há evidência suficiente: investigar ou escalar
para o plantão do laboratório, sem afirmar causa. O agente nunca faz merge;
escrita só como branch e PR draft.
