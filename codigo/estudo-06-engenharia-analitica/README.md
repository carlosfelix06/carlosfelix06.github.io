# Estudo 06 · Engenharia Analítica em Escala

## Pergunta e decisão operacional

Como decidir se os indicadores diários por produto podem ser publicados sem duplicar uma carga reprocessada nem deixar registros inválidos contaminarem a saída?

O pipeline sintético demonstra a decisão: publicar a Gold somente se qualidade e freshness passarem. No baseline, a aceitação Silver é 99,71% (acima do gate didático de 99,5%) e o p95 sintético é 854 s (abaixo do SLA didático de 900 s), então 90 agregados são publicados. No incidente adverso, 22 valores que eram válidos tornam-se negativos; a aceitação cai para 99,49%, o controle de qualidade falha e a Gold é bloqueada, apesar de freshness aprovado.

## Evidência comparável

| Controle | Baseline | Incidente de qualidade |
|---|---:|---:|
| Eventos únicos / registros de origem | 10.000 / 10.099 | 10.000 / 10.099 |
| Bronze após replay / inserções no replay | 10.099 / 0 | 10.099 / 0 |
| Aceitos na Silver | 9.971 (99,71%) | 9.949 (99,49%) |
| Quarentena: duplicatas / inválidos | 99 / 29 | 99 / 51 |
| Gate de qualidade (mínimo 99,5%) | PASS | FAIL |
| Freshness p95 / SLA máximo | 854 / 900 s — PASS | 854 / 900 s — PASS |
| Agregados Gold candidatos | 90 | 90 |
| Gold publicada / partições exportadas | 90 / 30 | 0 / 0 — bloqueada |

As contagens reconciliam: baseline `9.971 aceitos + 99 duplicatas + 29 inválidos = 10.099`; cenário adverso `9.949 + 99 + 51 = 10.099`. Anexar duas vezes os 10.099 registros por um método append-only criaria 20.198 linhas. O incidente isola o gate DQ: os registros de entrada, a idempotência e o freshness permanecem iguais, mas a queda de 99,71% para 99,49% muda a decisão de publicar para bloquear.

O pipeline calcula 90 agregados candidatos internamente no cenário adverso para permitir diagnóstico, mas o sumário marca `gold_publication` como `BLOCKED`, registra `gold_rows` e partições publicados como zero e não exporta a pasta `gold/`.

## Camadas e controles

- **Bronze:** preserva os registros recebidos. `source_record_id` é a chave técnica; a reinserção do mesmo lote é ignorada, sem apagar a entrada original.
- **Silver:** valida identificador, data, timestamps, valor não negativo e domínios de status/produto. Deduplica `event_id` de forma determinística e envia rejeições à quarentena com motivo.
- **Gold:** agrega eventos aceitos no grão `(event_date, product)`, com contagem de eventos, liquidações e valores sintéticos. Só exporta arquivos particionados por data quando ambos os gates passam.
- **Observabilidade:** `run_summary.json` reconcilia registros e rejeições, informa inserções no replay, taxa de aceitação, status de cada gate, p95 sintético, agregados candidatos e decisão de publicação.
- **Gates:** aceitação mínima de 99,5% dos eventos únicos e p95 de freshness de até 900 segundos. São parâmetros demonstrativos, não limites validados para uma operação.

## Dados, método e interpretação

O gerador determinístico cria 10.000 eventos artificiais distribuídos por 30 datas, com três categorias de produto, status e valores inteiros em centavos. A carga normal contém 99 cópias com novas chaves de origem e 29 registros inválidos. O cenário adverso muda para valor negativo os 22 primeiros eventos válidos, resultando em 51 inválidos. IDs `SYN-*`, valores e datas não representam pessoas, transações ou faturamento real; não há dados externos nem chamadas de rede.

Python e SQL da biblioteca padrão executam o experimento localmente, com SQLite em memória. O tempo de freshness é calculado pela diferença entre os timestamps de evento e ingestão **sintetizados**. Não é tempo de execução do pipeline nem medição de latência de serviço. O estudo não compara desempenho em cargas equivalentes e, portanto, não declara ganho de performance.

## Reproduzir

Requer Python 3.12+ e usa apenas a biblioteca padrão:

```bash
python "estudos/202611 - Engenharia Analitica em Escala/src/pipeline_engenharia_analitica.py" --output-dir /tmp/estudo06_baseline
python "estudos/202611 - Engenharia Analitica em Escala/src/pipeline_engenharia_analitica.py" --scenario quality-incident --output-dir /tmp/estudo06_quality_incident
python -m pytest "estudos/202611 - Engenharia Analitica em Escala/testes/test_pipeline_engenharia_analitica.py" -v
```

O diretório de saída deve estar vazio ou ser uma saída anterior deste pipeline. Cada execução produz Bronze, Silver, quarentena e observabilidade; `gold/` só existe quando os gates são aprovados. O arquivo `resultados/resumo_execucao.json` contém a saída versionada do baseline. A saída adversa é reproduzida pelo comando de cenário e verificada numericamente pelo teste de regressão.

## Fronteiras de validade e síntese final

O experimento prova que, nestes dados artificiais, a chave de origem evita recontar o replay e um gate explícito impede a publicação Gold abaixo do limite de qualidade, mesmo com freshness aprovado. A ação aplicável no pipeline demonstrado é manter a Gold retida e a quarentena disponível para investigação quando um contrato falhar.

SQLite e diretórios particionados validam regras e formatos localmente; não demonstram pruning, concorrência, throughput distribuído, custos nem SLA em PySpark ou Databricks. Os limites de 99,5% e 900 segundos são didáticos. O p95 é simulado a partir de timestamps, e não medido em execução. Nenhuma conclusão de performance, impacto financeiro ou comportamento de produção deve ser extrapolada deste fixture.
