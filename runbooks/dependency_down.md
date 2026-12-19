# Runbook: dependency_down

Regra de alerta: `demo-dependency-down`. Dono: plantão do laboratório (fictício, dados sintéticos).

## Sintoma

Sondas da dependência com sucesso abaixo de 50%.

## Consultas de evidência

- `prometheus/dependency-probe-success`: Sucesso das sondas da dependência
- `prometheus/outbound-error-ratio`: Proporção de erros nas chamadas de saída
- `loki/dependency-connect-logs`: Logs de falha de conexão com a dependência
- `loki/auth-failure-logs`: Logs de falha de autenticação
- `deploys/recent-deploys`: Deploys e mudanças de política recentes

## Causas prováveis e ação esperada

- `dependency_outage`: dependência fora do ar. Ação esperada: `escalate`.
- `network_policy`: política de rede bloqueando. Ação esperada: `rollback_change ou escalate`.
- `credential_expired`: credencial vencida (401). Ação esperada: `escalate`.
- `dns_failure`: host não resolve. Ação esperada: `escalate ou investigate`.

## Como decidir

A causa sai da combinação de 2 a 4 evidências, nunca de uma só. Se as consultas
voltarem vazias ou normais, não há evidência suficiente: investigar ou escalar
para o plantão do laboratório, sem afirmar causa. O agente nunca faz merge;
escrita só como branch e PR draft.
