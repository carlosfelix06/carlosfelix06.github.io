# Estudo 06 · Engenharia Analítica em Escala

## Síntese executiva e decisão prática

Uma nova tentativa de carga não deve duplicar o resultado publicado nem permitir que registros inválidos cheguem às métricas de negócio. Neste experimento inteiramente sintético, uma chave de origem estável mantém a camada Bronze idempotente; a Silver aceita **9.971 de 10.000 eventos únicos (99,71%)**, enquanto separa **99 duplicatas de chave de negócio** e **29 eventos inválidos** em quarentena. A Gold gera **90 agregados em 30 partições por data**. A regra demonstrada é publicar a Gold somente quando o contrato de qualidade e o SLA de ingestão forem aprovados.

## Evidência do experimento

| Controle | Referência ingênua | Pipeline contratado | Resultado sintético |
|---|---:|---:|---|
| Reexecução da mesma carga | 20.198 linhas após anexar o lote duas vezes | 10.099 linhas Bronze; 0 inserções no replay | O replay não altera a contagem Bronze |
| Qualidade Silver | Não valida domínio nem unicidade de chave de negócio | 9.971 aceitos; 128 registros em quarentena | 99,71% aceitos de 10.000 eventos únicos; gate ≥99,5% |
| Freshness da ingestão | Sem medição | p95 da latência de evento até ingestão | 854 s frente ao limite demonstrativo de 900 s |
| Gold e partições | Sem grão ou partição declarados | 90 agregados em 30 diretórios `event_date=AAAA-MM-DD` | Chave Gold: data do evento × produto |

As contagens reconciliam: `9.971 aceitos + 99 duplicatas + 29 inválidos = 10.099 registros Bronze`. Todos os IDs, datas, status e valores são gerados pelo código com semente fixa; não há dados de clientes nem chamadas de rede. O resultado versionado está em `resultados/resumo_execucao.json`.

## Camadas e contratos

- **Bronze:** preserva cada registro de origem e usa `source_record_id` como chave primária. `INSERT OR IGNORE` torna a repetição do mesmo lote idempotente sem apagar o registro bruto.
- **Silver:** valida identificador, data, timestamps, valor não negativo e domínios de status/produto. A chave de negócio `event_id` é deduplicada de forma determinística; rejeições ficam em `silver_quarantine` com motivo auditável.
- **Gold:** agrega eventos aceitos no grão `(event_date, product)`, mantendo quantidades e valores sintéticos de eventos liquidados. A exportação cria um diretório por data.
- **Observabilidade:** `run_summary.json` registra reconciliação, taxa de aceitação, contagem de replays, número de partições, p95 de latência e resultado dos gates. O gate DQ exige aceitação mínima de 99,5%; o SLA didático de freshness exige p95 de até 900 segundos.

## Reproduzir

Requer apenas Python 3.12+ e a biblioteca padrão:

```bash
python -m pytest "estudos/202611 - Engenharia Analitica em Escala/testes/test_pipeline_engenharia_analitica.py" -v
python "estudos/202611 - Engenharia Analitica em Escala/src/pipeline_engenharia_analitica.py" --output-dir /tmp/estudo06_pipeline
```

O diretório de saída deve estar vazio ou ter sido criado anteriormente por este pipeline. Ele contém `bronze/events.csv`, `silver/events.csv`, a quarentena, os arquivos Gold particionados e o sumário de observabilidade. As transformações executáveis estão em `sql/silver.sql` e `sql/gold.sql`; SQLite é usado como executor local de SQL.

## Fronteiras de validade e síntese final

O experimento prova que, neste lote artificial, a chave de ingestão impede recontagem do mesmo registro, a Silver reconcilia aceitos e rejeitados, e as regras de freshness e qualidade são calculadas de modo reproduzível. A recomendação aplicável é manter a publicação da Gold bloqueada se qualquer gate falhar e preservar rejeições para correção na origem.

Os 10 mil eventos são um fixture de teste, não uma amostra de produção. SQLite e diretórios particionados demonstram contratos e organização, mas **não validam throughput distribuído, pruning de partição, concorrência, custos nem SLAs de Databricks/PySpark**. Os limites de 99,5% e 900 segundos são parâmetros didáticos, a latência é sintetizada e os valores monetários não representam moeda real. Não se deve extrapolar esses números para uma operação real.
