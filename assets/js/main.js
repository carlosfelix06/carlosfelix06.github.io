
  window.toggleExtraTools = function() {
    const container = document.getElementById('tools-extra-container');
    const btn = document.getElementById('btn-toggle-tools');
    if (!container || !btn) return;
    const lang = document.documentElement.lang || 'pt';
    const dict = (typeof I18N_DATA !== 'undefined' && I18N_DATA[lang]) ? I18N_DATA[lang] : {};
    const isHidden = container.style.display === 'none' || container.style.display === '';
    if (isHidden) {
      container.style.display = 'block';
      btn.setAttribute('aria-expanded', 'true');
      const lessTxt = dict.tools_btn_less || 'Ver menos tecnologias';
      btn.innerHTML = '<span data-i18n="tools_btn_less">' + lessTxt + '</span> <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="18 15 12 9 6 15"></polyline></svg>';
    } else {
      container.style.display = 'none';
      btn.setAttribute('aria-expanded', 'false');
      const moreTxt = dict.tools_btn_more || 'Ver todas as tecnologias (+21)';
      btn.innerHTML = '<span data-i18n="tools_btn_more">' + moreTxt + '</span> <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>';
    }
  };

  window.toggleTrajectoryCases = function() {
    const container = document.getElementById('trajectory-cases-container');
    const btn = document.getElementById('btn-toggle-cases');
    if (!container || !btn) return;
    const lang = document.documentElement.lang || 'pt';
    const dict = (typeof I18N_DATA !== 'undefined' && I18N_DATA[lang]) ? I18N_DATA[lang] : {};
    const isHidden = container.style.display === 'none' || container.style.display === '';
    if (isHidden) {
      container.style.display = 'block';
      btn.setAttribute('aria-expanded', 'true');
      const lessTxt = dict.cases_btn_less || 'Ocultar Laboratório de Pesquisa & Benchmarks';
      btn.innerHTML = '<span data-i18n="cases_btn_less">' + lessTxt + '</span> <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="18 15 12 9 6 15"></polyline></svg>';
    } else {
      container.style.display = 'none';
      btn.setAttribute('aria-expanded', 'false');
      const moreTxt = dict.cases_btn_more || 'Ver Laboratório de Pesquisa & Benchmarks Autorais (+3)';
      btn.innerHTML = '<span data-i18n="cases_btn_more">' + moreTxt + '</span> <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>';
    }
  };

(function () {
  "use strict";

  function initMobileNav() {
    const navbar = document.querySelector("#navbar");
    const toggle = document.querySelector(".mobile-nav-toggle");
    if (!navbar || !toggle) return;

    toggle.addEventListener("click", function (e) {
      e.stopPropagation();
      const isOpen = navbar.classList.toggle("navbar-mobile");
      toggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
      const icon = toggle.querySelector("i");
      if (icon) {
        if (isOpen) {
          icon.classList.remove("bi-list");
          icon.classList.add("bi-x");
        } else {
          icon.classList.remove("bi-x");
          icon.classList.add("bi-list");
        }
      }
    });

    navbar.querySelectorAll("a").forEach(function (link) {
      link.addEventListener("click", function () {
        navbar.classList.remove("navbar-mobile");
        toggle.setAttribute("aria-expanded", "false");
        const icon = toggle.querySelector("i");
        if (icon) {
          icon.classList.remove("bi-x");
          icon.classList.add("bi-list");
        }
      });
    });

    document.addEventListener("click", function (e) {
      if (navbar.classList.contains("navbar-mobile") && !navbar.contains(e.target) && !toggle.contains(e.target)) {
        navbar.classList.remove("navbar-mobile");
        toggle.setAttribute("aria-expanded", "false");
        const icon = toggle.querySelector("i");
        if (icon) {
          icon.classList.remove("bi-x");
          icon.classList.add("bi-list");
        }
      }
    });
  }


  // ===================================================
  // INTERNACIONALIZAÇÃO (PT / EN / ES) COM LOCALSTORAGE
  // ===================================================
  const I18N_DATA = {
  "pt": {
    "tagline_pill": "Dados & Analytics",
    "nav_home": "Início",
    "nav_about": "Sobre & Trajetória",
    "nav_deliver": "O que entrega",
    "nav_tools": "Ferramentas",
    "nav_studies": "Vitrine de Estudos →",
    "nav_contact": "Contato",
    "hero_tag": "Dados · Analytics · Decisão",
    "hero_role": "Especialista em Dados & Analytics com foco em Risco de Crédito, Qualidade de Dados e Decisão Operacional",
    "hero_summary": "Conecto investigação profunda de regras e bases de dados a diagnósticos claros e ações operacionais que geram resultado direto para o negócio.",
    "hero_cta_studies": "Acessar Vitrine de Estudos →",
    "hero_cta_credit": "Ver Estudo de Crédito",
    "hero_card_kicker": "Últimos Estudos",
    "hero_card_sub": "Clique em qualquer entrega para abrir os dados e o código:",
    "hero_diff_label": "Previsão de Crédito · Banco Central",
    "hero_diff_val": "Reduziu o erro de projeção (MAE) em <strong>R$ 7,39 bi/mês (-54%)</strong> com calendário ANBIMA →",
    "hero_domain_label": "Qualidade de Dados & Cobrança · 30 mil contas",
    "hero_domain_val": "Estima <strong>NT$ 6,48M (97,6%)</strong> em simulação sob premissas operacionais; não é recuperação real →",
    "hero_method_label": "Base Única de Empresas (MDM) · 7.905 registros CVM",
    "hero_method_val": "Eliminou <strong>14,8%</strong> de duplicidades e unificou empresas e fundos em visão confiável →",
    "hero_avail_label": "Taxas Bancárias & Renda Regional · 138 Bancos + IBGE",
    "hero_avail_val": "Mapeou dispersão de até <strong>15,6x</strong> entre bancos e avaliou a renda regional separadamente →",
    "about_title": "Sobre mim & Trajetória",
    "about_sub": "Uma visão sobre a bagagem técnica, postura analítica e como gero impacto nas operações.",
    "about_bio_p1": "Atuo na interseção entre <strong>Dados, Analytics e Operações de Negócio</strong>, investigando a origem, a granularidade e as regras das informações para construir indicadores confiáveis, identificar oportunidades e apoiar decisões estratégicas e operacionais.",
    "about_quote": "“Indicadores consolidados podem esconder falhas operacionais. Uma análise eficiente começa pela qualidade dos dados, pelas regras de negócio e pela compreensão do problema.”",
    "about_bio_p2": "Com foco em <strong>risco de crédito, funil de conversão, conciliação de indicadores e qualidade de dados</strong>, uno ferramentas escaláveis (SQL avançado, pipelines em Python, DuckDB e Databricks) à modelagem de negócio (Power BI, DAX e governança de KPIs) para assegurar que liderança e operação tomem decisões alinhadas e rastreáveis.",
    "cred_edu_label": "01 · FORMAÇÃO ACADÊMICA",
    "cred_edu_title": "Formação em Computação, Big Data e Estatística",
    "cred_edu_desc": "• Bacharelado em <strong>Ciência da Computação</strong> (Faculdade Sumaré)<br>• Pós-graduação em <strong>Big Data</strong> (Univ. Anhembi Morumbi)<br>• Pós-graduação em <strong>Estatística Aplicada</strong> (FMU)",
    "cred_spec_label": "02 · ÁREAS DE ESPECIALIDADE",
    "cred_spec_title": "Frentes Centrais de Atuação",
    "cred_spec_desc": "• <strong>Crédito:</strong> Escoragem, políticas de limite, priorização de cobrança.<br>• <strong>Qualidade (DQ):</strong> Data contracts, monitoramento de ausência e drift.<br>• <strong>BI & Receita:</strong> Modelagem dimensional, funil e conciliação de bases.",
    "cred_ops_label": "03 · POSTURA OPERACIONAL",
    "cred_ops_title": "Do Diagnóstico à Ação",
    "cred_ops_desc": "• <strong>Rigor & Causalidade:</strong> Separação entre correlação e causalidade real.<br>• <strong>Comunicação em Camadas:</strong> Executiva para diretoria e técnica para squads.<br>• <strong>Reprodutibilidade:</strong> Pipelines auditáveis sem dependência de processos manuais.",
    "deliver_title": "O que eu entrego",
    "deliver_sub": "Capacidades analíticas aplicadas para resolver problemas reais de operações e gestão:",
    "deliv_dashboards": "Dashboards",
    "deliv_dashboards_p": "Painéis executivos com indicadores confiáveis, análises detalhadas e acompanhamento de resultados.",
    "deliv_dashboards_link": "Ver painéis e modelos →",
    "deliv_analyses": "Análises & Estudos",
    "deliv_analyses_p": "Investigações de crédito, cobrança e receita para identificar causas, riscos e oportunidades.",
    "deliv_analyses_link": "Ver estudo de crédito →",
    "deliv_automations": "Automações",
    "deliv_automations_p": "Processos em Python e SQL para reduzir retrabalho, validar informações e aumentar a eficiência.",
    "deliv_automations_link": "Ver pipeline e simulador →",
    "deliv_governance": "Governança de Dados",
    "deliv_governance_p": "Qualidade, conciliação e regras de negócio para garantir consistência e confiabilidade dos indicadores.",
    "deliv_governance_link": "Ver auditoria e DQ →",
    "deliv_quality": "Qualidade de Dados",
    "deliv_quality_p": "Avaliação do impacto de dados ausentes no risco de crédito e nas decisões.",
    "deliv_quality_link": "Ver estudo de qualidade →",
    "deliv_traceability": "Rastreabilidade",
    "deliv_traceability_p": "Código versionado, documentação técnica e histórico das regras e transformações aplicadas.",
    "deliv_traceability_link": "Ver repositório no GitHub ↗",
    "tools_title": "Ferramentas & Tecnologias",
    "tools_sub": "Ecossistema tecnológico organizado por especialidade para engenharia de dados, modelagem preditiva e analytics:",
    "showcase_title": "Vitrine de Estudos & Projetos",
    "showcase_sub": "Análises aprofundadas com metodologia reproduzível, dados quantitativos e impacto direto na decisão operacional:",
    "showcase_recent_badge": "Últimos Estudos Publicados (Vitrine em Destaque)",
    "study04_badge": "Estudo 04 · Backtest BCB SGS",
    "study04_meta": "Piso de Ruído na Projeção de Concessões de Crédito PF · 57 meses reais",
    "study04_title": "Previsão de Crédito PF: Backtest Walk-Forward e Efeito Calendário",
    "study04_desc": "Incluir feriados nacionais ANBIMA e dias úteis reduz o erro absoluto de projeção (MAE) de <strong>R$ 13,63 bi para R$ 6,24 bi/mês (-R$ 7,39 bi/mês em acurácia de planejamento)</strong> e coloca <strong>97,0%</strong> dos meses na meta ±5%. <em>Método:</em> backtest walk-forward em 33 origens reais (<code>wMAPE 2,79% · Ljung-Box p = 0,403</code>).",
    "study04_btn_study": "Ler Estudo e Método →",
    "study04_btn_json": "Dados JSON",
    "study05_badge": "Estudo 05 · Política de Crédito & Decisão",
    "study05_meta": "GiveMeSomeCredit (OpenML 46929) · 150.000 registros históricos",
    "study05_title": "Otimização de Política de Crédito: Maximizando o Retorno com Score e Machine Learning",
    "study05_desc": "Separa eliminatórios por gravidade (<code>R1→R2→R3</code>) e aplica uma Matriz 3×3 na R4: <strong>5,05M u.m.</strong> de P&amp;L simulado (+10,9% sobre a regra rígida de 4,55M), Bad Rate EAD de <strong>1,05%</strong> (perda bruta de 0,69%) e aprovação de 49,68%. O RF 1D pareado chega a 5,08M (−0,49%): a matriz entrega governança auditável em 9 faixas, não acurácia extra.",
    "study05_btn_study": "Ler Estudo e Simulador →",
    "study06_badge": "Estudo 06 · Engenharia Analítica em Escala",
    "study06_meta": "10.000 eventos sintéticos · SQL + Python",
    "study06_title": "Engenharia Analítica em Escala: SQL, Qualidade e Observabilidade",
    "study06_desc": "Arquitetura Medalhão local (Bronze → Silver → Quarentena → Gold) com simulador de gates: replay idempotente (0 duplicações vs 20.198), <strong>99,71%</strong> aceitos no baseline e bloqueio automático da Gold sob incidente (99,49%); fixture sintético sem medição de throughput distribuído.",
    "study06_btn_study": "Ler Estudo e Simulador →",
    "study06_btn_method": "Código e SQL ↗",
    "study_synthesis_link": "Ler Estudo 07 · IA, ML e Decisões (Simulador FinOps) →",
    "hero_policy_label": "Concessão de Crédito & IA · 150 mil registros históricos",
    "hero_policy_val": "Aprovação de <strong>49,68%</strong> com P&amp;L simulado de <strong>5,05M u.m.</strong> (+10,9% sobre a regra rígida de 4,55M) e Bad Rate EAD de <strong>1,05%</strong> (perda bruta de 0,69%) →",
    "study03_badge": "Estudo 03 · 138 Bancos + 108 UF-Anos",
    "study03_meta": "BCB Olinda (11m) + IBGE 2022–2025",
    "study03_title": "Onde Bancos Cobram Mais Caro e Limites da Renda Regional",
    "study03_desc": "Duas conclusões independentes, sem inferência causal: o posicionamento das taxas de <strong>138 bancos</strong> persiste por 11 meses (<code>ρ = 0,866</code>); em <strong>108 UF-anos</strong>, renda estadual isolada não supera a inércia ao prever inadimplência (<code>MAE 1,28 vs 0,95 p.p.</code>).",
    "study03_btn_study": "Ler Estudo e Método →",
    "study03_btn_code": "Código ↗",
    "sidebar_title": "Demais Estudos",
    "sidebar_badge": "Acervo",
    "sidebar_intro": "Estudos aprofundados com simuladores interativos e modelos executivos:",
    "study01_badge": "Estudo 01 · UCI Credit Default",
    "study01_title": "Impacto da Qualidade dos Dados no Risco de Inadimplência",
    "study01_desc": "Em experimento simulado com 30.000 contas UCI, tratamento nativo de ausências + Perda Esperada estima <strong>NT$ 6,48M (97,6%) sob premissas operacionais</strong>; não é recuperação efetiva observada em operação real.",
    "study01_btn_study": "Ler estudo →",
    "study01_btn_sim": "Simulador",
    "study01_btn_code": "Código ↗",
    "study02_badge": "Estudo 02 · Dados Abertos CVM",
    "study02_title": "Unificação de Cadastros Duplicados (MDM) na Base CVM",
    "study02_desc": "Separa sobrevivência determinística e pareamento: a regra de Recência diverge em <strong>33/42</strong> conflitos de status (<strong>78,6%</strong>), não uma medida de acurácia; Entity Resolution sem CNPJ é avaliada à parte (<code>PR-AUC 0,884</code>).",
    "study02_btn_study": "Ler estudo →",
    "study02_btn_sim": "Simulador",
    "study02_btn_code": "Código ↗",
    "sidebar_catalog_link": "Ver Estudos 01–07 completos",
    "catalog_title": "Vitrine de Estudos Analíticos",
    "catalog_sub": "Estudos de caso reais e dados públicos sobre Risco de Crédito, Qualidade de Dados, Resolução de Entidades e Econometria.",
    "catalog_back_home": "← Voltar ao Portfólio Principal",
    "contact_title": "Entre em Contato",
    "contact_sub": "Disponível para posições de Especialista / Sênior em Dados, Analytics, Risco de Crédito e Inteligência de Negócio:",
    "contact_btn_li": "Conectar no LinkedIn →",
    "contact_btn_gh": "Explorar Repositório no GitHub",
    "contact_loc_label": "Localização",
    "contact_loc_val": "São Paulo, SP — Brasil (Híbrido / Remoto)",
    "contact_li_label": "LinkedIn Profissional",
    "contact_email_label": "E-mail Direto",
    "contact_repo_label": "Projetos & Código",
    "footer_rights": "Carlos Santos. Todos os direitos reservados.",
    "cat_hero_tag": "Catálogo de estudos",
    "cat_hero_title": "Vitrine de Estudos",
    "cat_hero_role": "Análises com escopo, métricas e limitações documentados",
    "cat_intro_label": "Vitrine de Estudos",
    "cat_intro_title": "Estudos publicados",
    "cat_intro_desc": "Casos analíticos reproduzíveis baseados exclusivamente em fontes de dados públicas oficiais ou benchmarks públicos anonimizados (UCI Machine Learning Repository, Dados Abertos CVM, IBGE PNAD Contínua, Banco Central do Brasil SGS e GiveMeSomeCredit / OpenML #46929).",
    "cat_card01_badge": "Estudo 01 · UCI Credit Default",
    "cat_card01_title": "Impacto da Qualidade dos Dados no Risco de Inadimplência",
    "cat_card01_desc": "Experimento simulado em 30.000 contas UCI estima NT$ 6,48M (97,6%) sob premissas operacionais; é retorno contrafactual, não recuperação efetiva em operação real.",
    "cat_card02_badge": "Estudo 02 · Dados Abertos CVM",
    "cat_card02_title": "Unificação de Cadastros Duplicados (MDM) na Base CVM",
    "cat_card02_desc": "Separa a regra determinística de sobrevivência com CNPJ (33/42 status divergentes por recência) da acurácia de pareamento sem CNPJ (Entity Resolution, PR-AUC 0,884).",
    "cat_card03_badge": "Estudo 03 · 138 Bancos + 108 UF-Anos",
    "cat_card03_title": "Onde Bancos Cobram Mais Caro e Limites da Renda Regional",
    "cat_card03_desc": "Duas conclusões independentes, sem inferência causal: há persistência no posicionamento das taxas de 138 bancos; renda estadual isolada não supera a inércia na previsão para 2025 (MAE 1,28 vs 0,95 p.p.).",
    "cat_card04_badge": "Estudo 04 · Banco Central SGS",
    "cat_card04_title": "Previsão de Crédito PF: Backtest Walk-Forward e Efeito Calendário",
    "cat_card04_desc": "Ajustar por feriados nacionais ANBIMA e dias úteis reduz o erro absoluto de projeção (MAE) em R$ 7,39 bi/mês (de R$ 13,63 bi para R$ 6,24 bi/mês · wMAPE 2,79%) e acerta 97,0% dos meses na meta ±5%.",
    "cat_card05_badge": "Estudo 05 · 150 mil registros históricos (OpenML)",
    "cat_card05_title": "Otimização de Política de Crédito: Maximizando o Retorno com Score e Machine Learning",
    "cat_card05_desc": "Simulação Otimizada 2D aprova 49,68% com Bad Rate EAD de 1,05% e 5,05M u.m. (+10,9% vs rígida). P&amp;L decomposto em -255k + 14k + 739k (Cluster B @ 7%), com break-even em 75,9% de adesão.",
    "cat_card06_badge": "Estudo 06 · Engenharia Analítica em Escala",
    "cat_card06_title": "Engenharia Analítica em Escala: SQL, Qualidade e Observabilidade",
    "cat_card06_desc": "Arquitetura Medalhão local (Python + SQL) com replay idempotente, quarentena auditável e simulador de gates: 99,71% aceitos no baseline vs bloqueio automático da Gold em 99,49%.",
    "cat_synthesis_badge": "Estudo 07 · IA, ML e Decisões",
    "cat_synthesis_title": "A Inteligência Artificial está realmente melhorando as decisões?",
    "cat_synthesis_desc": "Evidências públicas UCI e OpenML + simulador FinOps (Heurística vs ML vs IA Híbrida): trade-offs de ROI, latência (8 ms vs 1.841 ms), adesão ≥ 75,9% e checklist de governança.",
    "cat_btn_read": "Ler estudo →",
    "cat_btn_code_data": "<i class='bi bi-github'></i> Código e Dados ↗",
    "cat_btn_code_res": "<i class='bi bi-github'></i> Código e Resultados ↗",
    "footer_home_link": "Início",
    "tools_cat_01": "<span class='badge-dot'></span> 01 · Linguagens &amp; Engenharia de Dados",
    "tools_cat_02": "<span class='badge-dot'></span> 02 · Analytics &amp; Machine Learning",
    "tools_cat_03": "<span class='badge-dot'></span> 03 · Bancos de Dados &amp; Infraestrutura",
    "tools_cat_04": "<span class='badge-dot'></span> 04 · Business Intelligence &amp; Produtividade",
    "tools_btn_more": "Ver todas as tecnologias (+21)",
    "tools_btn_less": "Ver menos tecnologias",
    "cases_btn_more": "Ver Laboratório de Pesquisa &amp; Benchmarks Autorais (+3)",
    "cases_btn_less": "Ocultar Laboratório de Pesquisa &amp; Benchmarks",
    "study03_kpi1_label": "Persistência de Preço (11m)",
    "study03_kpi2_label": "Spread Não-Consignado (81 inst.)",
    "study03_kpi3_label": "Painel 108 UF-Anos (OOS 2025)",
    "showcase_btn_json": "Dados JSON",
    "showcase_btn_code_data": "Código e Dados ↗",
    "tools_role_python": "Pipelines &amp; ML",
    "tools_role_sql": "Consultas &amp; ETL",
    "tools_role_pyspark": "Proc. Distribuído",
    "tools_role_databricks": "Big Data &amp; Lakehouse",
    "tools_role_duckdb": "Analytics Local",
    "tools_role_polars": "Alta Velocidade",
    "tools_role_pandas": "Data Wrangling",
    "tools_role_scikit_learn": "Modelagem Preditiva",
    "tools_role_xgboost": "Gradient Boosting",
    "tools_role_statsmodels": "Inferência Estatística",
    "tools_role_jupyterlab": "Exploração &amp; POCs",
    "tools_role_power_bi": "Dashboards &amp; DAX",
    "tools_role_plotly": "Visualizações Interativas",
    "tools_role_streamlit": "Web Data Apps",
    "tools_role_postgresql": "Bancos Relacionais",
    "tools_role_sql_server": "T-SQL &amp; Procedures",
    "tools_role_aws": "Cloud Storage &amp; S3",
    "tools_role_aws_glue": "Catálogo &amp; ETL",
    "tools_role_athena": "Consultas Serverless",
    "tools_role_docker": "Containers &amp; Ambientes",
    "tools_role_git": "Versionamento",
    "tools_role_excel": "Modelagem &amp; Validação",
    "tools_role_powerpoint": "Apresentação Executiva",
    "tools_role_dax": "Cálculos Analíticos",
    "tools_role_power_query": "ETL &amp; Linguagem M",
    "tools_role_github": "CI/CD &amp; Portfólio",
    "tools_role_vscode": "IDE &amp; Dev",
    "tools_role_parquet": "Armazenamento Colunar",
    "btn_code_and_data": "<i class='bi bi-github'></i> Código e Dados ↗",
    "hero_btn_resume": "Conectar no LinkedIn",
    "hero_btn_contact": "Contato Direto",
    "contact_btn_resume": "Conectar no LinkedIn →",
        "traj_title": "Trajetória Corporativa em Grandes Instituições",
    "traj_sub": "Histórico formal com instituições financeiras e consultorias",
    "traj_1_period": "2025 – Atual",
    "traj_1_company": "BTG Pactual",
    "traj_1_role": "Especialista em Dados",
    "traj_1_desc": "Análise de dados de crédito, receita e produtos financeiros para traduzir demandas de negócio em KPIs e diagnósticos de funil; reconciliação de fontes, regras de negócio e qualidade dos dados com Python, SQL, Databricks e Apache Spark.",
    "traj_1_stack": "<strong>Stack Corporativa:</strong> Databricks, Apache Spark, Python, SQL, Git",
    "traj_2_period": "2023 – 2024",
    "traj_2_company": "CredSystem Administradora de Cartões",
    "traj_2_role": "Cientista de Dados Sênior",
    "traj_2_desc": "Modelagem e análise de risco de crédito; simulação de cenários de inadimplência e rentabilidade de carteiras; relatórios analíticos em Power BI para clientes internos/externos com SAS, SQL, Databricks e Python (Random Forest).",
    "traj_2_stack": "<strong>Stack Corporativa:</strong> SAS, Databricks, Python, SQL, Power BI",
    "traj_3_period": "2022 – 2023",
    "traj_3_company": "Banco Bradesco",
    "traj_3_role": "Cientista de Dados Sênior",
    "traj_3_desc": "Modelagem de risco de crédito e simulações de KPIs de carteira; gestão e otimização de rotinas em SAS; esteiras de modelagem com Teradata, Hive, SQL e automações estatísticas em Python.",
    "traj_3_stack": "<strong>Stack Corporativa:</strong> SAS, Teradata, Hive, SQL, Python",
    "traj_4_period": "2021 – 2022",
    "traj_4_company": "Ernst &amp; Young (EY)",
    "traj_4_role": "Consultor FSO Sênior (Cliente: Bradesco Crédito)",
    "traj_4_desc": "Consultoria ao Departamento de Políticas de Crédito do Banco Bradesco em modelagem de risco; simulação de cenários contrafactuais de políticas e apresentação de estudos analíticos em comitês executivos.",
    "traj_4_stack": "<strong>Stack Corporativa:</strong> SAS, SQL, Python, Comitês de Risco",
    "traj_5_period": "2017 – 2021",
    "traj_5_company": "Marfrig · SulAmérica (Concentrix) · Carrefour (Vermont)",
    "traj_5_role": "Especialista &amp; Analista Sênior MIS / BI",
    "traj_5_desc": "Consolidação de informações operacionais, dimensionamento e forecast, modelagem dimensional em SQL Server e MySQL, elaboração de painéis no Power BI e automação de rotinas em VBA.",
    "traj_5_stack": "<strong>Stack Corporativa:</strong> SQL Server, MySQL, Power BI, DAX, VBA",
    "cred_block_title": "Atuação Corporativa &amp; Rigor Ético de Informações",
    "cred_block_desc": "As tecnologias corporativas (Databricks, Spark, Teradata, SAS, Power BI) refletem minha atuação profissional direta nas instituições financeiras acima. Por motivos de confidencialidade bancária e sigilo corporativo, dados proprietários de clientes e estratégias internas não são expostos. Os benchmarks quantitativos a seguir foram desenvolvidos de forma <strong>independente e aberta com bases públicas oficiais</strong> para demonstrar capacidade analítica, rigor científico e código reproduzível.",
    "cases_title": "Laboratório de Pesquisa Aplicada &amp; Benchmarks Autorais",
    "cases_badge": "Bases Públicas · Código Aberto &amp; Auditável no GitHub",
    "case1_badge": "Benchmark 01 · Política &amp; Decisão",
    "case1_kpi": "+10,94% P&amp;L Simulado",
    "case1_title": "Política de Crédito em Camadas &amp; Early Warning (GiveMeSomeCredit / 150k registros)",
    "case1_prob": "<strong>Problema:</strong> Regras de corte único descartavam bons pagadores ou abriam margem para inadimplência oculta por falta de visão combinada de curto e longo prazo.",
    "case1_act": "<strong>Atuação no Experimento:</strong> Modelagem de funil de gravidade (R1→R4) com Matriz 3×3 calibrada, isolando 1.794 contas em risco oculto (6,35% Bad Rate) e alcançando Bad Rate EAD de 1,054% (0,685% perda LGD 65%).",
    "case1_stack": "<strong>Stack do Estudo:</strong> Python, Scikit-learn, Pandas, NumPy, HTML/Plotly Interativo",
    "case2_badge": "Benchmark 03 · Governança &amp; MDM",
    "case2_kpi": "81,57% Recall Fim a Fim",
    "case2_title": "Resolução de Entidades &amp; Golden Record Cadastral (Dados Abertos CVM / 7.905 registros)",
    "case2_prob": "<strong>Problema:</strong> Múltiplos sistemas legados e cadastros públicos divergentes geravam duplicidade e quebra de relacionamento B2B.",
    "case2_act": "<strong>Atuação no Experimento:</strong> Benchmark de Entity Resolution para medir acurácia de pareamento e, separadamente, auditoria das regras de sobrevivência determinística, que divergem em 33 de 42 conflitos de status.",
    "case2_stack": "<strong>Stack do Estudo:</strong> Python, Scikit-learn (HistGradientBoosting), Jaro-Winkler, Levenshtein",
    "case3_badge": "Benchmark 02 · Forecasting &amp; Finanças",
    "case3_kpi": "-54% Erro de Previsão",
    "case3_title": "Previsão de Concessões com Calendário ANBIMA (Banco Central SGS / 180 meses)",
    "case3_prob": "<strong>Problema:</strong> Desvios nas metas orçamentárias mensais causados pela variação de feriados móveis e dias úteis entre meses consecutivos.",
    "case3_act": "<strong>Atuação no Experimento:</strong> Modelagem Ridge sazonal com feriados ANBIMA, reduzindo o MAE de R$ 13,63 bi para R$ 6,24 bi/mês em 33 origens de backtest (-R$ 1,23 bi/mês incremental comprovado na ablação).",
    "case3_stack": "<strong>Stack do Estudo:</strong> Python, Statsmodels, NumPy (`busdaycalendar`), APIs BCB SGS, Walk-Forward"
  },
  "en": {
    "tagline_pill": "Data & Analytics",
    "nav_home": "Home",
    "nav_about": "About & Career",
    "nav_deliver": "What I Deliver",
    "nav_tools": "Tools & Stack",
    "nav_studies": "Studies Showcase →",
    "nav_contact": "Contact",
    "hero_tag": "Data · Analytics · Decision",
    "hero_role": "Data & Analytics Specialist focused on Credit Risk, Data Quality and Operational Decision-Making",
    "hero_summary": "I connect in-depth investigation of business rules and databases to clear diagnostics and operational actions that drive direct business value.",
    "hero_cta_studies": "Explore Studies Showcase →",
    "hero_cta_credit": "View Credit Study",
    "hero_card_kicker": "Latest Studies",
    "hero_card_sub": "Click any outcome below to inspect the open data and code:",
    "hero_policy_label": "Credit Policy & AI · 150k Historical Records",
    "hero_policy_val": "<strong>49.68%</strong> approval with simulated P&amp;L of <strong>5.05M units</strong> (+10.9% vs. the 4.55M rigid policy) and <strong>1.05%</strong> EAD Bad Rate (0.69% gross loss) →",
    "hero_diff_label": "Credit Forecasting · Central Bank",
    "hero_diff_val": "Cut forecast MAE by <strong>R$ 7.39 bn/month (-54%)</strong> with ANBIMA holiday calendar →",
    "hero_domain_label": "Data Quality & Collections · 30k Accounts",
    "hero_domain_val": "Estimated <strong>NT$ 6.48M (97.6%)</strong> in a simulated experiment under operating assumptions; not actual recovery →",
    "hero_method_label": "Unified Registry (MDM) · 7,905 CVM Records",
    "hero_method_val": "Eliminated <strong>14.8%</strong> duplicates and built a single, reliable entity view →",
    "hero_avail_label": "Bank Rates & Regional Income · 138 Banks + IBGE",
    "hero_avail_val": "Mapped rate spreads up to <strong>15.6x</strong> and separately tested regional income →",
    "about_title": "About Me & Career",
    "about_sub": "A perspective on technical background, analytical mindset, and operational impact.",
    "about_bio_p1": "I operate at the intersection of <strong>Data, Analytics, and Business Operations</strong>, investigating the lineage, granularity, and business logic of information to build reliable indicators, identify opportunities, and support strategic and operational decisions.",
    "about_quote": "“Aggregated metrics can hide critical operational failures. Efficient analysis starts with data quality, business rules, and a deep understanding of the problem.”",
    "about_bio_p2": "Focused on <strong>credit risk, conversion funnels, KPI reconciliation, and data quality</strong>, I combine scalable tools (advanced SQL, Python pipelines, DuckDB, Databricks) with business modeling (Power BI, DAX, KPI governance) to ensure leadership and operations execute auditable, aligned decisions.",
    "cred_edu_label": "01 · ACADEMIC BACKGROUND",
    "cred_edu_title": "Education in Computing, Big Data & Statistics",
    "cred_edu_desc": "• B.S. in <strong>Computer Science</strong> (Faculdade Sumaré)<br>• Postgraduate in <strong>Big Data</strong> (Univ. Anhembi Morumbi)<br>• Postgraduate in <strong>Applied Statistics</strong> (FMU)",
    "cred_spec_label": "02 · CORE SPECIALIZATIONS",
    "cred_spec_title": "Key Areas of Expertise",
    "cred_spec_desc": "• <strong>Credit:</strong> Scoring models, credit limit policies, collections prioritization.<br>• <strong>Quality (DQ):</strong> Data contracts, missingness monitoring, and drift detection.<br>• <strong>BI & Revenue:</strong> Dimensional modeling, funnel tracking, and base reconciliation.",
    "cred_ops_label": "03 · OPERATIONAL POSTURE",
    "cred_ops_title": "From Diagnostic to Action",
    "cred_ops_desc": "• <strong>Rigor & Causality:</strong> Clear separation between correlation and true causality.<br>• <strong>Layered Communication:</strong> Executive summaries for leadership, deep technical specs for squads.<br>• <strong>Reproducibility:</strong> Auditable data pipelines with zero dependency on manual steps.",
    "deliver_title": "What I Deliver",
    "deliver_sub": "Applied analytical capabilities solving real-world challenges in business operations and management:",
    "deliv_dashboards": "Dashboards",
    "deliv_dashboards_p": "Executive dashboards with dependable KPIs, granular drill-downs, and outcome tracking.",
    "deliv_dashboards_link": "View dashboards & models →",
    "deliv_analyses": "Analytics & Studies",
    "deliv_analyses_p": "Deep investigations into credit risk, collections, and revenue to uncover root causes and opportunities.",
    "deliv_analyses_link": "View credit study →",
    "deliv_automations": "Automations",
    "deliv_automations_p": "Automated pipelines in Python and SQL to reduce manual effort, validate data contracts, and boost efficiency.",
    "deliv_automations_link": "View pipeline & simulator →",
    "deliv_governance": "Data Governance",
    "deliv_governance_p": "Data quality audits, reconciliation, and business rules governance to ensure indicator consistency.",
    "deliv_governance_link": "View audit & DQ →",
    "deliv_quality": "Data Quality",
    "deliv_quality_p": "Assessing the impact of missing data on credit risk and decisions.",
    "deliv_quality_link": "View data quality study →",
    "deliv_traceability": "Traceability",
    "deliv_traceability_p": "Version-controlled code, comprehensive technical documentation, and full transformation audit trails.",
    "deliv_traceability_link": "View GitHub repository ↗",
    "tools_title": "Tools & Technologies",
    "tools_sub": "Technological ecosystem organized by domain for data engineering, predictive modeling, and analytics:",
    "showcase_title": "Studies & Projects Showcase",
    "showcase_sub": "In-depth analyses with reproducible methodology, quantitative data, and direct operational impact:",
    "showcase_recent_badge": "Latest Published Studies (Featured Showcase)",
    "study04_badge": "Study 04 · Central Bank SGS Backtest",
    "study04_meta": "Noise Floor in Household Credit Granting Projections · 57 real months",
    "study04_title": "Household Credit Forecasting: Walk-Forward Backtest & Calendar Effects",
    "study04_desc": "Adding Brazilian national (ANBIMA) holidays and business days cuts monthly forecast error (MAE) from <strong>R$ 13.63 bn to R$ 6.24 bn (-R$ 7.39 bn/month in planning accuracy)</strong>, hitting the ±5% target in <strong>97.0%</strong> of months. <em>Method:</em> 33-origin walk-forward backtest (<code>wMAPE 2.79% · Ljung-Box p = 0.403</code>).",
    "study04_btn_study": "Read Study & Method →",
    "study04_btn_json": "JSON Data",
    "study05_badge": "Study 05 · Credit Policy & Decisioning",
    "study05_meta": "GiveMeSomeCredit (OpenML 46929) · 150,000 historical records",
    "study05_title": "How a 2D Policy (Score × Random Forest) Lifts Return on EAD to 4.14% vs RF 1D & Rigid",
    "study05_desc": "Separates knock-outs by severity (<code>R1→R2→R3</code>) and applies a 3×3 matrix in R4: <strong>5.05M units</strong> simulated P&amp;L (+10.9% vs. the 4.55M rigid policy), <strong>1.05%</strong> EAD Bad Rate (0.69% gross loss), and 49.68% approval. Paired RF 1D returns 5.08M (−0.49%): the matrix provides auditable governance across 9 bands.",
    "study05_btn_study": "Read Study & Simulator →",
    "study06_badge": "Study 06 · Analytics Engineering at Scale",
    "study06_meta": "10,000 synthetic events · SQL + Python",
    "study06_title": "Analytics Engineering at Scale: SQL, Data Quality & Observability",
    "study06_desc": "Local Medallion architecture (Bronze → Silver → Quarantine → Gold) with interactive gate simulator: idempotent replay (0 duplicates vs 20,198), <strong>99.71%</strong> accepted at baseline and automatic Gold block under incident (99.49%); synthetic fixture without distributed throughput.",
    "study06_btn_study": "Read Study & Simulator →",
    "study06_btn_method": "Code & SQL ↗",
    "study_synthesis_link": "Read Study 07 · AI, ML & Decisions (FinOps Simulator) →",
    "study03_badge": "Study 03 · 138 Banks + 108 State-Years",
    "study03_meta": "BCB Olinda (11m) + IBGE 2022–2025",
    "study03_title": "Where Banks Charge Most & Why Income Alone Fails to Predict Credit",
    "study03_desc": "Two independent conclusions, without causal inference: rate positioning across <strong>138 banks</strong> persists for 11 months (<code>ρ = 0.866</code>); across <strong>108 state-years</strong>, state income alone does not beat inertia in predicting defaults (<code>MAE 1.28 vs 0.95 pp</code>).",
    "study03_btn_study": "Read Study & Method →",
    "study03_btn_code": "Code ↗",
    "sidebar_title": "Other Pipeline Studies",
    "sidebar_badge": "Archive",
    "sidebar_intro": "In-depth studies with interactive simulators and executive decision models:",
    "study01_badge": "Study 01 · UCI Credit Default",
    "study01_title": "Impact of Data Quality on Default Risk",
    "study01_desc": "In a simulation on 30,000 UCI accounts, native missing-value handling + Expected Loss estimates <strong>NT$ 6.48M (97.6%) under operating assumptions</strong>; this is not recovery observed in real operations.",
    "study01_btn_study": "Read study →",
    "study01_btn_sim": "Simulator",
    "study01_btn_code": "Code ↗",
    "study02_badge": "Study 02 · CVM Open Data",
    "study02_title": "Entity Deduplication & Golden Record (MDM) on CVM Data",
    "study02_desc": "Separates deterministic survivorship from matching: the recency rule yields <strong>33/42</strong> conflicting statuses (<strong>78.6%</strong>), not a matching-accuracy score; Entity Resolution without CNPJ is evaluated separately (<code>PR-AUC 0.884</code>).",
    "study02_btn_study": "Read study →",
    "study02_btn_sim": "Simulator",
    "study02_btn_code": "Code ↗",
    "sidebar_catalog_link": "View all Studies 01–07",
    "catalog_title": "Analytical Studies Showcase",
    "catalog_sub": "Real-world case studies and open data on Credit Risk, Data Quality, Entity Resolution, and Econometrics.",
    "catalog_back_home": "← Back to Main Portfolio",
    "contact_title": "Get in Touch",
    "contact_sub": "Available for Specialist / Senior roles in Data, Analytics, Credit Risk and Business Intelligence:",
    "contact_btn_li": "Connect on LinkedIn →",
    "contact_btn_gh": "Explore Repository on GitHub",
    "contact_loc_label": "Location",
    "contact_loc_val": "São Paulo, SP — Brazil (Hybrid / Remote)",
    "contact_li_label": "Professional LinkedIn",
    "contact_email_label": "Direct Email",
    "contact_repo_label": "Projects & Code",
    "footer_rights": "Carlos Santos. All rights reserved.",
    "cat_hero_tag": "Studies Catalogue",
    "cat_hero_title": "Studies Showcase",
    "cat_hero_role": "Analyses with documented scope, metrics, and explicit limitations",
    "cat_intro_label": "Studies Showcase",
    "cat_intro_title": "Published Studies",
    "cat_intro_desc": "Reproducible analytical case studies based exclusively on official public data sources and anonymized public benchmarks (UCI Machine Learning Repository, CVM Open Data, IBGE PNAD Contínua, Central Bank of Brazil SGS, and GiveMeSomeCredit / OpenML #46929).",
    "cat_card01_badge": "Study 01 · UCI Credit Default",
    "cat_card01_title": "Impact of Data Quality on Default Risk",
    "cat_card01_desc": "Simulation on 30,000 UCI accounts estimates NT$ 6.48M (97.6%) under operating assumptions; this is a counterfactual estimate, not actual recovery in real operations.",
    "cat_card02_badge": "Study 02 · CVM Open Data",
    "cat_card02_title": "Entity Deduplication & Golden Record (MDM) on CVM Data",
    "cat_card02_desc": "Separates deterministic survivorship (33/42 status conflicts under recency) from matching accuracy without CNPJ (Entity Resolution, PR-AUC 0.884).",
    "cat_card03_badge": "Study 03 · 138 Banks + 108 State-Years",
    "cat_card03_title": "Where Banks Charge Most & Limits of Regional Income",
    "cat_card03_desc": "Two independent findings, without causal inference: bank rate positioning persists across 138 institutions; state income alone does not beat inertia in the 2025 default prediction test.",
    "cat_card04_badge": "Study 04 · Central Bank SGS",
    "cat_card04_title": "Household Credit Forecasting: Walk-Forward Backtest & Calendar Effects",
    "cat_card04_desc": "Adjusting for Brazilian national holidays (ANBIMA) and business days reduces monthly forecast MAE by R$ 7.39 bn/month (wMAPE 2.79%) with 97.0% of months inside ±5%.",
    "cat_card05_badge": "Study 05 · 150k Historical Records (OpenML)",
    "cat_card05_title": "Credit Policy Optimization: Maximizing Returns with Score and Machine Learning",
    "cat_card05_desc": "Optimized 2D simulation approves 49.68% with 1.05% EAD Bad Rate and 5.05M P&amp;L (+10.9% vs rigid). P&amp;L bridge decomposes into -255k + 14k + 739k (Cluster B @ 7%), with a 75.9% acceptance break-even.",
    "cat_card06_badge": "Study 06 · Analytics Engineering at Scale",
    "cat_card06_title": "Analytics Engineering at Scale: SQL, Data Quality & Observability",
    "cat_card06_desc": "Local Medallion pipeline (Python + SQL) with idempotent replay, auditable quarantine and gate simulator: 99.71% accepted at baseline vs automatic Gold block at 99.49%.",
    "cat_synthesis_badge": "Study 07 · AI, ML & Decisions",
    "cat_synthesis_title": "Is Artificial Intelligence Really Improving Decisions?",
    "cat_synthesis_desc": "Public UCI & OpenML benchmarks + FinOps simulator (Heuristics vs ML vs Hybrid AI): ROI trade-offs, latency (8 ms vs 1,841 ms), 75.9% adoption break-even and governance checklist.",
    "cat_btn_read": "Read study →",
    "cat_btn_code_data": "<i class='bi bi-github'></i> Code &amp; Data ↗",
    "cat_btn_code_res": "<i class='bi bi-github'></i> Code &amp; Results ↗",
    "footer_home_link": "Home",
    "tools_cat_01": "<span class='badge-dot'></span> 01 · Languages &amp; Data Engineering",
    "tools_cat_02": "<span class='badge-dot'></span> 02 · Analytics &amp; Machine Learning",
    "tools_cat_03": "<span class='badge-dot'></span> 03 · Databases &amp; Cloud Infrastructure",
    "tools_cat_04": "<span class='badge-dot'></span> 04 · Business Intelligence &amp; Productivity",
    "tools_btn_more": "View all technologies (+21)",
    "tools_btn_less": "Show fewer technologies",
    "cases_btn_more": "View Applied Research Lab &amp; Benchmarks (+3)",
    "cases_btn_less": "Hide Applied Research Lab &amp; Benchmarks",
    "study03_kpi1_label": "Price Persistence (11m)",
    "study03_kpi2_label": "Non-Payroll Loan Spread (81 banks)",
    "study03_kpi3_label": "108 State-Year Panel (2025 OOS)",
    "showcase_btn_json": "JSON Data",
    "showcase_btn_code_data": "Code &amp; Data ↗",
    "tools_role_python": "Pipelines &amp; ML",
    "tools_role_sql": "Queries &amp; ETL",
    "tools_role_pyspark": "Distributed Processing",
    "tools_role_databricks": "Big Data &amp; Lakehouse",
    "tools_role_duckdb": "Local Analytics",
    "tools_role_polars": "High Performance",
    "tools_role_pandas": "Data Wrangling",
    "tools_role_scikit_learn": "Predictive Modeling",
    "tools_role_xgboost": "Gradient Boosting",
    "tools_role_statsmodels": "Statistical Inference",
    "tools_role_jupyterlab": "Exploration &amp; POCs",
    "tools_role_power_bi": "Dashboards &amp; DAX",
    "tools_role_plotly": "Interactive Visualizations",
    "tools_role_streamlit": "Web Data Apps",
    "tools_role_postgresql": "Relational Databases",
    "tools_role_sql_server": "T-SQL &amp; Procedures",
    "tools_role_aws": "Cloud Storage &amp; S3",
    "tools_role_aws_glue": "Catalog &amp; ETL",
    "tools_role_athena": "Serverless Queries",
    "tools_role_docker": "Containers &amp; Environments",
    "tools_role_git": "Version Control",
    "tools_role_excel": "Modeling &amp; Validation",
    "tools_role_powerpoint": "Executive Presentations",
    "tools_role_dax": "Analytical Calculations",
    "tools_role_power_query": "ETL &amp; M Language",
    "tools_role_github": "CI/CD &amp; Portfolio",
    "tools_role_vscode": "IDE &amp; Development",
    "tools_role_parquet": "Columnar Storage",
    "btn_code_and_data": "<i class='bi bi-github'></i> Code &amp; Data ↗",
    "hero_btn_resume": "Connect on LinkedIn",
    "hero_btn_contact": "Direct Contact",
    "contact_btn_resume": "Connect on LinkedIn →",
        "traj_title": "Corporate Career in Major Institutions",
    "traj_sub": "Formal track record with financial institutions and consultancies",
    "traj_1_period": "2025 – Present",
    "traj_1_company": "BTG Pactual",
    "traj_1_role": "Data Specialist",
    "traj_1_desc": "Analysis of credit, revenue, and financial product data to translate business requirements into KPIs and funnel diagnostics; source reconciliation, business rules, and data quality using Python, SQL, Databricks, and Apache Spark.",
    "traj_1_stack": "<strong>Corporate Stack:</strong> Databricks, Apache Spark, Python, SQL, Git",
    "traj_2_period": "2023 – 2024",
    "traj_2_company": "CredSystem Card Administrator",
    "traj_2_role": "Senior Data Scientist",
    "traj_2_desc": "Credit risk modeling and analysis; simulation of portfolio delinquency and profitability scenarios; analytical reporting in Power BI for internal/external stakeholders with SAS, SQL, Databricks, and Python (Random Forest).",
    "traj_2_stack": "<strong>Corporate Stack:</strong> SAS, Databricks, Python, SQL, Power BI",
    "traj_3_period": "2022 – 2023",
    "traj_3_company": "Banco Bradesco",
    "traj_3_role": "Senior Data Scientist",
    "traj_3_desc": "Credit risk modeling and portfolio KPI simulations; management and optimization of analytical routines in SAS; modeling data pipelines using Teradata, Hive, SQL, and statistical automation in Python.",
    "traj_3_stack": "<strong>Corporate Stack:</strong> SAS, Teradata, Hive, SQL, Python",
    "traj_4_period": "2021 – 2022",
    "traj_4_company": "Ernst &amp; Young (EY)",
    "traj_4_role": "Senior FSO Consultant (Client: Bradesco Credit Department)",
    "traj_4_desc": "Consulting for Banco Bradesco's Credit Policy Department in risk modeling; counterfactual policy scenario simulation and analytical defense in executive risk committees.",
    "traj_4_stack": "<strong>Corporate Stack:</strong> SAS, SQL, Python, Risk Committees",
    "traj_5_period": "2017 – 2021",
    "traj_5_company": "Marfrig · SulAmérica (Concentrix) · Carrefour (Vermont)",
    "traj_5_role": "Specialist &amp; Senior MIS / BI Analyst",
    "traj_5_desc": "Operational data consolidation, capacity planning, and forecasting; dimensional modeling in SQL Server and MySQL; executive dashboard design in Power BI and automation routines in VBA.",
    "traj_5_stack": "<strong>Corporate Stack:</strong> SQL Server, MySQL, Power BI, DAX, VBA",
    "cred_block_title": "Corporate Practice &amp; Ethical Information Rigor",
    "cred_block_desc": "Corporate technologies (Databricks, Spark, Teradata, SAS, Power BI) reflect my direct professional delivery at the financial institutions above. For banking confidentiality reasons, proprietary client data and internal strategies are never exposed. The quantitative benchmarks below were developed <strong>independently and openly with official public data</strong> to demonstrate analytical acumen, scientific rigor, and reproducible code.",
    "cases_title": "Applied Research Lab &amp; Authorial Benchmarks",
    "cases_badge": "Public Datasets · Open &amp; Auditable Code on GitHub",
    "case1_badge": "Benchmark 01 · Policy &amp; Decision",
    "case1_kpi": "+10.94% Simulated P&amp;L",
    "case1_title": "Tiered Credit Policy Funnel &amp; Early Warning (GiveMeSomeCredit / 150k records)",
    "case1_prob": "<strong>Problem:</strong> Single-cutoff rules rejected creditworthy borrowers or allowed hidden delinquency due to lack of a combined short- and long-term risk view.",
    "case1_act": "<strong>Action in Benchmark:</strong> Tiered severity funnel (R1→R4) with calibrated 3×3 Matrix, isolating 1,794 hidden-risk accounts (6.35% Bad Rate) and achieving 1.054% EAD Bad Rate (0.685% loss at 65% LGD).",
    "case1_stack": "<strong>Study Stack:</strong> Python, Scikit-learn, Pandas, NumPy, HTML/Plotly Interactive",
    "case2_badge": "Benchmark 03 · Governance &amp; MDM",
    "case2_kpi": "81.57% End-to-End Recall",
    "case2_title": "Entity Resolution &amp; Golden Record Architecture (CVM Open Data / 7,905 records)",
    "case2_prob": "<strong>Problem:</strong> Multiple legacy systems and diverging public records generated entity duplication and broke B2B relationship tracking.",
    "case2_act": "<strong>Action in Benchmark:</strong> Entity Resolution benchmark measuring matching accuracy, plus a separate audit of deterministic survivorship rules that diverge in 33 of 42 status conflicts.",
    "case2_stack": "<strong>Study Stack:</strong> Python, Scikit-learn (HistGradientBoosting), Jaro-Winkler, Levenshtein",
    "case3_badge": "Benchmark 02 · Forecasting &amp; Finance",
    "case3_kpi": "-54% Forecast Error",
    "case3_title": "Credit Origination Forecast with ANBIMA Calendar (Central Bank SGS / 180 months)",
    "case3_prob": "<strong>Problem:</strong> Monthly budget variances caused by shifting holidays and differing banking business days across months.",
    "case3_act": "<strong>Action in Benchmark:</strong> Seasonal Ridge modeling with national banking business days, reducing MAE from R$ 13.63B to R$ 6.24B/month across 33 backtest origins (-R$ 1.23B/month incremental gain from ANBIMA holidays in ablation).",
    "case3_stack": "<strong>Study Stack:</strong> Python, Statsmodels, NumPy (`busdaycalendar`), APIs BCB SGS, Walk-Forward"
  },
  "es": {
    "tagline_pill": "Datos & Analytics",
    "nav_home": "Inicio",
    "nav_about": "Sobre Mí & Trayectoria",
    "nav_deliver": "Lo que entrego",
    "nav_tools": "Herramientas",
    "nav_studies": "Vitrina de Estudios →",
    "nav_contact": "Contacto",
    "hero_tag": "Datos · Analytics · Decisión",
    "hero_role": "Especialista en Datos & Analytics con foco en Riesgo de Crédito, Calidad de Datos y Decisión Operativa",
    "hero_summary": "Conecto la investigación profunda de reglas de negocio y bases de datos con diagnósticos claros y acciones operativas que generan impacto directo en el negocio.",
    "hero_cta_studies": "Acceder a Vitrina de Estudios →",
    "hero_cta_credit": "Ver Estudio de Crédito",
    "hero_card_kicker": "Últimos Estudios",
    "hero_card_sub": "Haz clic en cualquier resultado para ver los datos y el código:",
    "hero_policy_label": "Concesión de Crédito & IA · 150 mil registros históricos",
    "hero_policy_val": "Aprobación del <strong>49,68%</strong> con P&amp;L simulado de <strong>5,05M u.m.</strong> (+10,9% frente a la política rígida de 4,55M) y Bad Rate EAD del <strong>1,05%</strong> (pérdida bruta del 0,69%) →",
    "hero_diff_label": "Previsión de Crédito · Banco Central",
    "hero_diff_val": "Redujo el error de proyección (MAE) en <strong>R$ 7,39 mil M/mes (-54%)</strong> con feriados ANBIMA →",
    "hero_domain_label": "Calidad de Datos & Cobranza · 30 mil cuentas",
    "hero_domain_val": "Estimación de <strong>NT$ 6,48M (97,6%)</strong> en una simulación bajo supuestos operativos; no es recuperación real →",
    "hero_method_label": "Base Única de Empresas (MDM) · 7.905 registros CVM",
    "hero_method_val": "Eliminó <strong>14,8%</strong> de duplicidades y creó una visión única y confiable de empresas →",
    "hero_avail_label": "Tasas Bancarias e Ingreso Regional · 138 Bancos + IBGE",
    "hero_avail_val": "Mapeó una dispersión de hasta <strong>15,6x</strong> entre bancos y evaluó el ingreso regional por separado →",
    "about_title": "Sobre mí & Trayectoria",
    "about_sub": "Una visión sobre la base técnica, la postura analítica y cómo genero impacto en las operaciones.",
    "about_bio_p1": "Actúo en la intersección entre <strong>Datos, Analytics y Operaciones de Negocio</strong>, investigando el origen, granularidad y reglas de la información para construir indicadores confiables, identificar oportunidades y apoyar decisiones estratégicas y operativas.",
    "about_quote": "“Los indicadores consolidados pueden ocultar fallas operativas. Un análisis eficiente comienza por la calidad de los datos, las reglas de negocio y la comprensión del problema.”",
    "about_bio_p2": "Con foco en <strong>riesgo de crédito, embudo de conversión, conciliación de indicadores y calidad de datos</strong>, uno herramientas escalables (SQL avanzado, pipelines en Python, DuckDB y Databricks) al modelado de negocio (Power BI, DAX y gobernanza de KPIs) para asegurar que liderazgo y operación tomen decisiones alineadas y auditables.",
    "cred_edu_label": "01 · FORMACIÓN ACADÉMICA",
    "cred_edu_title": "Formación en Computación, Big Data y Estadística",
    "cred_edu_desc": "• Licenciatura en <strong>Ciencias de la Computación</strong> (Facultad Sumaré)<br>• Posgrado en <strong>Big Data</strong> (Univ. Anhembi Morumbi)<br>• Posgrado en <strong>Estadística Aplicada</strong> (FMU)",
    "cred_spec_label": "02 · ÁREAS DE ESPECIALIDAD",
    "cred_spec_title": "Frentes Centrales de Actuación",
    "cred_spec_desc": "• <strong>Crédito:</strong> Scoring, políticas de límite, priorización de cobranza.<br>• <strong>Calidad (DQ):</strong> Data contracts, monitoreo de ausencias y drift.<br>• <strong>BI & Ingresos:</strong> Modelado dimensional, embudo y conciliación de bases.",
    "cred_ops_label": "03 · POSTURA OPERATIVA",
    "cred_ops_title": "Del Diagnóstico a la Acción",
    "cred_ops_desc": "• <strong>Rigor & Causalidad:</strong> Separación entre correlación y causalidad real.<br>• <strong>Comunicación en Capas:</strong> Ejecutiva para dirección y técnica para squads.<br>• <strong>Reproducibilidad:</strong> Pipelines auditables sin dependencia de procesos manuales.",
    "deliver_title": "Lo que entrego",
    "deliver_sub": "Capacidades analíticas aplicadas para resolver problemas reales de operaciones y gestión:",
    "deliv_dashboards": "Dashboards",
    "deliv_dashboards_p": "Paneles ejecutivos con indicadores confiables, análisis detallados y seguimiento de resultados.",
    "deliv_dashboards_link": "Ver paneles y modelos →",
    "deliv_analyses": "Análisis & Estudios",
    "deliv_analyses_p": "Investigaciones de crédito, cobranza e ingresos para identificar causas, riesgos y oportunidades.",
    "deliv_analyses_link": "Ver estudio de crédito →",
    "deliv_automations": "Automatizaciones",
    "deliv_automations_p": "Procesos en Python y SQL para reducir retrabajo, validar contratos de datos y aumentar la eficiencia.",
    "deliv_automations_link": "Ver pipeline y simulador →",
    "deliv_governance": "Gobernanza de Datos",
    "deliv_governance_p": "Calidad, conciliación y reglas de negocio para garantizar consistencia y confiabilidad de indicadores.",
    "deliv_governance_link": "Ver auditoría y DQ →",
    "deliv_quality": "Calidad de Datos",
    "deliv_quality_p": "Evaluación del impacto de datos ausentes en el riesgo de crédito y las decisiones.",
    "deliv_quality_link": "Ver estudio de calidad →",
    "deliv_traceability": "Trazabilidad",
    "deliv_traceability_p": "Código versionado, documentación técnica e historial de transformaciones y reglas aplicadas.",
    "deliv_traceability_link": "Ver repositorio en GitHub ↗",
    "tools_title": "Herramientas & Tecnologías",
    "tools_sub": "Ecosistema tecnológico organizado por especialidad para ingeniería de datos, modelado predictivo y analytics:",
    "showcase_title": "Vitrina de Estudios & Proyectos",
    "showcase_sub": "Análisis profundos con metodología reproducible, datos cuantitativos e impacto operativo directo:",
    "showcase_recent_badge": "Últimos Estudios Publicados (Vitrina Destacada)",
    "study04_badge": "Estudio 04 · Backtest BCB SGS",
    "study04_meta": "Piso de Ruido en la Proyección de Concesiones de Crédito PF · 57 meses reales",
    "study04_title": "Previsión de Crédito PF: Backtest Walk-Forward y Efecto Calendario",
    "study04_desc": "Incluir feriados nacionales ANBIMA y días hábiles reduce el error de proyección (MAE) de <strong>R$ 13,63 mil M a R$ 6,24 mil M/mes (-R$ 7,39 mil M/mes)</strong> y ubica el <strong>97,0%</strong> de los meses en la meta ±5%. <em>Método:</em> backtest walk-forward en 33 meses reales (<code>wMAPE 2,79% · Ljung-Box p = 0,403</code>).",
    "study04_btn_study": "Leer Estudio y Método →",
    "study04_btn_json": "Datos JSON",
    "study05_badge": "Estudio 05 · Política de Crédito y Decisión",
    "study05_meta": "GiveMeSomeCredit (OpenML 46929) · 150.000 registros históricos",
    "study05_title": "Cómo Política 2D (Score × Random Forest) Eleva Retorno s/ EAD a 4,14% vs RF 1D y Rígida",
    "study05_desc": "Separa filtros por gravedad (<code>R1→R2→R3</code>) y aplica una matriz 3×3 en R4: <strong>5,05M u.m.</strong> de P&amp;L simulado (+10,9% frente a la política rígida de 4,55M), Bad Rate EAD del <strong>1,05%</strong> (pérdida bruta del 0,69%) y aprobación del 49,68%. RF 1D pareado alcanza 5,08M (−0,49%): la matriz ofrece gobernanza auditable en 9 bandas.",
    "study05_btn_study": "Leer Estudio y Simulador →",
    "study06_badge": "Estudio 06 · Ingeniería Analítica a Escala",
    "study06_meta": "10.000 eventos sintéticos · SQL + Python",
    "study06_title": "Ingeniería Analítica a Escala: SQL, Calidad y Observabilidad",
    "study06_desc": "Arquitectura Medallón local (Bronze → Silver → Cuarentena → Gold) con simulador de gates: reproceso idempotente (0 duplicaciones vs 20.198), <strong>99,71%</strong> aceptados en baseline y bloqueo automático de Gold bajo incidente (99,49%); datos sintéticos sin throughput distribuido.",
    "study06_btn_study": "Leer Estudio y Simulador →",
    "study06_btn_method": "Código y SQL ↗",
    "study_synthesis_link": "Leer Estudio 07 · IA, ML y Decisiones (Simulador FinOps) →",
    "study03_badge": "Estudio 03 · 138 Bancos + 108 UF-Años",
    "study03_meta": "BCB Olinda (11m) + IBGE 2022–2025",
    "study03_title": "Dónde Cobran Más Caro los Bancos y Por Qué el Ingreso Solo Falla",
    "study03_desc": "Dos conclusiones independientes, sin inferencia causal: el posicionamiento de tasas en <strong>138 bancos</strong> persiste 11 meses (<code>ρ = 0,866</code>); en <strong>108 UF-años</strong>, el ingreso estatal aislado no supera la inercia al predecir morosidad (<code>MAE 1,28 vs 0,95 p.p.</code>).",
    "study03_btn_study": "Leer Estudio y Método →",
    "study03_btn_code": "Código ↗",
    "sidebar_title": "Demás Estudios del Pipeline",
    "sidebar_badge": "Acervo",
    "sidebar_intro": "Estudios profundos con simuladores interactivos y modelos ejecutivos de decisión:",
    "study01_badge": "Estudio 01 · UCI Credit Default",
    "study01_title": "Impacto de la Calidad de los Datos en el Riesgo de Morosidad",
    "study01_desc": "En una simulación con 30.000 cuentas UCI, el tratamiento nativo de ausencias + Pérdida Esperada estima <strong>NT$ 6,48M (97,6%) bajo supuestos operativos</strong>; no es recuperación observada en operaciones reales.",
    "study01_btn_study": "Leer estudio →",
    "study01_btn_sim": "Simulador",
    "study01_btn_code": "Código ↗",
    "study02_badge": "Estudio 02 · Datos Abiertos CVM",
    "study02_title": "Unificación de Registros Duplicados (MDM) en la Base CVM",
    "study02_desc": "Separa supervivencia determinística y matching: la regla de Recencia produce <strong>33/42</strong> estados en conflicto (<strong>78,6%</strong>), no una medida de precisión; Entity Resolution sin CNPJ se evalúa aparte (<code>PR-AUC 0,884</code>).",
    "study02_btn_study": "Leer estudio →",
    "study02_btn_sim": "Simulador",
    "study02_btn_code": "Código ↗",
    "sidebar_catalog_link": "Ver todos los Estudios 01–07",
    "catalog_title": "Vitrina de Estudios Analíticos",
    "catalog_sub": "Casos de estudio reales y datos públicos sobre Riesgo de Crédito, Calidad de Datos, Resolución de Entidades y Econometría.",
    "catalog_back_home": "← Volver al Portafolio Principal",
    "contact_title": "Póngase en Contacto",
    "contact_sub": "Disponible para puestos de Especialista / Sénior en Datos, Analytics, Riesgo de Crédito e Inteligencia de Negocio:",
    "contact_btn_li": "Conectar en LinkedIn →",
    "contact_btn_gh": "Explorar Repositorio en GitHub",
    "contact_loc_label": "Ubicación",
    "contact_loc_val": "São Paulo, SP — Brasil (Híbrido / Remoto)",
    "contact_li_label": "LinkedIn Profesional",
    "contact_email_label": "Correo Directo",
    "contact_repo_label": "Proyectos & Código",
    "footer_rights": "Carlos Santos. Todos los derechos reservados.",
    "cat_hero_tag": "Catálogo de estudios",
    "cat_hero_title": "Vitrina de Estudios",
    "cat_hero_role": "Análisis con alcance, métricas y limitaciones documentadas",
    "cat_intro_label": "Vitrina de Estudios",
    "cat_intro_title": "Estudios publicados",
    "cat_intro_desc": "Casos analíticos reproducibles basados exclusivamente en fuentes públicas oficiales y benchmarks públicos anonimizados (UCI Machine Learning Repository, Datos Abiertos CVM, IBGE PNAD Contínua, Banco Central do Brasil SGS y GiveMeSomeCredit / OpenML #46929).",
    "cat_card01_badge": "Estudio 01 · UCI Credit Default",
    "cat_card01_title": "Impacto de la calidad de los datos en el riesgo de morosidad",
    "cat_card01_desc": "La simulación en 30.000 cuentas UCI estima NT$ 6,48M (97,6%) bajo supuestos operativos; es una estimación contrafactual, no recuperación efectiva en operaciones reales.",
    "cat_card02_badge": "Estudio 02 · Datos Abiertos CVM",
    "cat_card02_title": "Unificación de Registros Duplicados (MDM) en la Base CVM",
    "cat_card02_desc": "Separa supervivencia determinística (33/42 conflictos de estado bajo Recencia) de la precisión del matching sin CNPJ (Entity Resolution, PR-AUC 0,884).",
    "cat_card03_badge": "Estudio 03 · 138 Bancos + 108 UF-Años",
    "cat_card03_title": "Dónde Cobran Más Caro los Bancos y Límites del Ingreso Regional",
    "cat_card03_desc": "Dos hallazgos independientes, sin inferencia causal: persiste el posicionamiento de tasas bancarias; el ingreso estatal aislado no supera la inercia en la predicción de 2025.",
    "cat_card04_badge": "Estudio 04 · Banco Central SGS",
    "cat_card04_title": "Previsión de Crédito PF: Backtest Walk-Forward y Efecto Calendario",
    "cat_card04_desc": "Ajustar por feriados nacionales ANBIMA y días hábiles reduce el error mensual (MAE) en R$ 7,39 mil M/mes (wMAPE 2,79%) y acierta 97,0% de los meses en ±5%.",
    "cat_card05_badge": "Estudio 05 · 150 mil registros históricos (OpenML)",
    "cat_card05_title": "Optimización de Política de Crédito: Maximizando Retorno con Score e Inteligencia Artificial",
    "cat_card05_desc": "Simulación Optimizada 2D aprueba 49,68% con Bad Rate EAD de 1,05% y 5,05M (+10,9% vs rígida). P&amp;L descompuesto en -255k + 14k + 739k (Cluster B @ 7%), con umbral de 75,9% de aceptación.",
    "cat_card06_badge": "Estudio 06 · Ingeniería Analítica a Escala",
    "cat_card06_title": "Ingeniería Analítica a Escala: SQL, Calidad y Observabilidad",
    "cat_card06_desc": "Arquitectura Medallón local (Python + SQL) con reproceso idempotente, cuarentena auditable y simulador de gates: 99,71% aceptados en baseline vs bloqueo automático de Gold en 99,49%.",
    "cat_synthesis_badge": "Estudio 07 · IA, ML y Decisiones",
    "cat_synthesis_title": "¿La Inteligencia Artificial realmente mejora las decisiones?",
    "cat_synthesis_desc": "Evidencias públicas UCI y OpenML + simulador FinOps (Heurística vs ML vs IA Híbrida): trade-offs de ROI, latencia (8 ms vs 1.841 ms), umbral de adhesión ≥ 75,9% y checklist de gobernanza.",
    "cat_btn_read": "Leer estudio →",
    "cat_btn_code_data": "<i class='bi bi-github'></i> Código y Datos ↗",
    "cat_btn_code_res": "<i class='bi bi-github'></i> Código y Resultados ↗",
    "footer_home_link": "Inicio",
    "tools_cat_01": "<span class='badge-dot'></span> 01 · Lenguajes e Ingeniería de Datos",
    "tools_cat_02": "<span class='badge-dot'></span> 02 · Analytics &amp; Machine Learning",
    "tools_cat_03": "<span class='badge-dot'></span> 03 · Bases de Datos e Infraestructura",
    "tools_cat_04": "<span class='badge-dot'></span> 04 · Business Intelligence y Productividad",
    "tools_btn_more": "Ver todas las tecnologías (+21)",
    "tools_btn_less": "Ver menos tecnologías",
    "cases_btn_more": "Ver Laboratorio de Investigación y Benchmarks (+3)",
    "cases_btn_less": "Ocultar Laboratorio de Investigación y Benchmarks",
    "study03_kpi1_label": "Persistencia de Precios (11m)",
    "study03_kpi2_label": "Spread No Consignado (81 inst.)",
    "study03_kpi3_label": "Panel 108 UF-Años (OOS 2025)",
    "showcase_btn_json": "Datos JSON",
    "showcase_btn_code_data": "Código y Datos ↗",
    "tools_role_python": "Pipelines y ML",
    "tools_role_sql": "Consultas y ETL",
    "tools_role_pyspark": "Procesamiento distribuido",
    "tools_role_databricks": "Big Data y Lakehouse",
    "tools_role_duckdb": "Analytics local",
    "tools_role_polars": "Alto rendimiento",
    "tools_role_pandas": "Preparación de datos",
    "tools_role_scikit_learn": "Modelado predictivo",
    "tools_role_xgboost": "Gradient Boosting",
    "tools_role_statsmodels": "Inferencia estadística",
    "tools_role_jupyterlab": "Exploración y POCs",
    "tools_role_power_bi": "Dashboards y DAX",
    "tools_role_plotly": "Visualizaciones interactivas",
    "tools_role_streamlit": "Aplicaciones web de datos",
    "tools_role_postgresql": "Bases de datos relacionales",
    "tools_role_sql_server": "T-SQL y procedimientos",
    "tools_role_aws": "Almacenamiento en la nube y S3",
    "tools_role_aws_glue": "Catálogo y ETL",
    "tools_role_athena": "Consultas sin servidor",
    "tools_role_docker": "Contenedores y entornos",
    "tools_role_git": "Control de versiones",
    "tools_role_excel": "Modelado y validación",
    "tools_role_powerpoint": "Presentaciones ejecutivas",
    "tools_role_dax": "Cálculos analíticos",
    "tools_role_power_query": "ETL y lenguaje M",
    "tools_role_github": "CI/CD y portafolio",
    "tools_role_vscode": "IDE y desarrollo",
    "tools_role_parquet": "Almacenamiento columnar",
    "btn_code_and_data": "<i class='bi bi-github'></i> Código y Datos ↗",
    "hero_btn_resume": "Conectar en LinkedIn",
    "hero_btn_contact": "Contacto Directo",
    "contact_btn_resume": "Conectar en LinkedIn →",
        "traj_title": "Trayectoria Corporativa en Grandes Instituciones",
    "traj_sub": "Historial formal con instituciones financieras y consultoras",
    "traj_1_period": "2025 – Actual",
    "traj_1_company": "BTG Pactual",
    "traj_1_role": "Especialista en Datos",
    "traj_1_desc": "Análisis de datos de crédito, ingresos y productos financieros para traducir demandas de negocio en KPIs y diagnósticos de embudo; conciliación de fuentes, reglas de negocio y calidad de datos con Python, SQL, Databricks y Apache Spark.",
    "traj_1_stack": "<strong>Stack Corporativo:</strong> Databricks, Apache Spark, Python, SQL, Git",
    "traj_2_period": "2023 – 2024",
    "traj_2_company": "CredSystem Administradora de Tarjetas",
    "traj_2_role": "Científico de Datos Sénior",
    "traj_2_desc": "Modelado y análisis de riesgo de crédito; simulación de escenarios de morosidad y rentabilidad de cartera; reportes analíticos en Power BI para clientes internos/externos con SAS, SQL, Databricks y Python (Random Forest).",
    "traj_2_stack": "<strong>Stack Corporativo:</strong> SAS, Databricks, Python, SQL, Power BI",
    "traj_3_period": "2022 – 2023",
    "traj_3_company": "Banco Bradesco",
    "traj_3_role": "Científico de Datos Sénior",
    "traj_3_desc": "Modelado de riesgo de crédito y simulaciones de KPIs de cartera; gestión y optimización de rutinas en SAS; pipelines de modelado con Teradata, Hive, SQL y automatización estadística en Python.",
    "traj_3_stack": "<strong>Stack Corporativo:</strong> SAS, Teradata, Hive, SQL, Python",
    "traj_4_period": "2021 – 2022",
    "traj_4_company": "Ernst &amp; Young (EY)",
    "traj_4_role": "Consultor FSO Sénior (Cliente: Bradesco Crédito)",
    "traj_4_desc": "Consultoría al Departamento de Políticas de Crédito del Banco Bradesco en modelado de riesgo; simulación de escenarios contrafácticos de políticas y defensa en comités ejecutivos de riesgo.",
    "traj_4_stack": "<strong>Stack Corporativo:</strong> SAS, SQL, Python, Comités de Riesgo",
    "traj_5_period": "2017 – 2021",
    "traj_5_company": "Marfrig · SulAmérica (Concentrix) · Carrefour (Vermont)",
    "traj_5_role": "Especialista &amp; Analista Sénior MIS / BI",
    "traj_5_desc": "Consolidación de información operativa, dimensionamiento y pronósticos; modelado dimensional en SQL Server y MySQL; elaboración de tableros en Power BI y automatización en VBA.",
    "traj_5_stack": "<strong>Stack Corporativo:</strong> SQL Server, MySQL, Power BI, DAX, VBA",
    "cred_block_title": "Práctica Corporativa &amp; Rigor Ético de Información",
    "cred_block_desc": "Las tecnologías corporativas (Databricks, Spark, Teradata, SAS, Power BI) reflejan mi entrega profesional directa en las instituciones financieras anteriores. Por motivos de confidencialidad bancaria, los datos y estrategias propietarias nunca se exponen. Los siguientes benchmarks cuantitativos se desarrollaron de forma <strong>independiente y abierta con bases públicas oficiales</strong> para demostrar solvencia analítica, rigor científico y código reproducible.",
    "cases_title": "Laboratorio de Investigación Aplicada &amp; Benchmarks Autoriales",
    "cases_badge": "Bases Públicas · Código Abierto y Auditable en GitHub",
    "case1_badge": "Benchmark 01 · Política &amp; Decisión",
    "case1_kpi": "+10,94% P&amp;L Simulado",
    "case1_title": "Embudo de Política de Crédito en Capas &amp; Early Warning (GiveMeSomeCredit / 150k registros)",
    "case1_prob": "<strong>Problema:</strong> Las reglas de corte único descartaban buenos pagadores o permitían morosidad oculta por falta de visión combinada de corto y largo plazo.",
    "case1_act": "<strong>Acción en Benchmark:</strong> Modelado de embudo de gravedad (R1→R4) con Matriz 3×3 calibrada, aislando 1.794 cuentas en riesgo oculto (6,35% Bad Rate) y logrando Bad Rate EAD de 1,054% (0,685% pérdida a LGD 65%).",
    "case1_stack": "<strong>Stack del Estudio:</strong> Python, Scikit-learn, Pandas, NumPy, HTML/Plotly Interactivo",
    "case2_badge": "Benchmark 03 · Gobernanza &amp; MDM",
    "case2_kpi": "81,57% Recall Fin a Fin",
    "case2_title": "Resolución de Entidades &amp; Golden Record Catastral (Datos Abiertos CVM / 7.905 registros)",
    "case2_prob": "<strong>Problema:</strong> Múltiples sistemas heredados y registros públicos divergentes generaban duplicidad y rompían el seguimiento de relaciones B2B.",
    "case2_act": "<strong>Acción en Benchmark:</strong> Benchmark de Entity Resolution para medir precisión del matching, además de una auditoría separada de reglas determinísticas de supervivencia que difieren en 33 de 42 conflictos de estado.",
    "case2_stack": "<strong>Stack del Estudio:</strong> Python, Scikit-learn (HistGradientBoosting), Jaro-Winkler, Levenshtein",
    "case3_badge": "Benchmark 02 · Forecasting &amp; Finanzas",
    "case3_kpi": "-54% Error de Proyección",
    "case3_title": "Proyección de Crédito con Calendario ANBIMA (Banco Central SGS / 180 meses)",
    "case3_prob": "<strong>Problema:</strong> Desvíos en las metas presupuestarias mensuales causados por la variación de feriados móviles y días hábiles entre meses consecutivos.",
    "case3_act": "<strong>Acción en Benchmark:</strong> Modelado Ridge estacional con feriados bancarios ANBIMA, reduciendo el MAE de R$ 13,63 mil M a R$ 6,24 mil M/mes en 33 orígenes (-R$ 1,23 mil M/mes incremental en ablación).",
    "case3_stack": "<strong>Stack del Estudio:</strong> Python, Statsmodels, NumPy (`busdaycalendar`), APIs BCB SGS, Walk-Forward"
  }
};

  function applyLanguage(lang) {
    if (!I18N_DATA[lang]) lang = "pt";
    try { localStorage.setItem("portfolio_user_lang", lang); } catch (e) {}
    document.documentElement.lang = lang;

    const codeEl = document.getElementById("lang-current-code");
    if (codeEl) codeEl.textContent = lang.toUpperCase();

    document.querySelectorAll(".lang-option").forEach(btn => {
      btn.classList.toggle("active", btn.getAttribute("data-lang") === lang);
    });

    const dict = I18N_DATA[lang] || {};
    document.querySelectorAll("[data-i18n]").forEach(el => {
      const key = el.getAttribute("data-i18n");
      if (dict[key]) {
        el.innerHTML = dict[key];
      }
    });

    // Sincronismo com Google Translate para tradução contínua de parágrafos dos estudos
    try {
      const domain = window.location.hostname;
      if (lang === "pt") {
        document.cookie = "googtrans=; expires=Thu, 01 Jan 1970 00:00:00 UTC; path=/;";
        document.cookie = "googtrans=; expires=Thu, 01 Jan 1970 00:00:00 UTC; path=/; domain=" + domain + ";";
      } else {
        document.cookie = "googtrans=/pt/" + lang + "; path=/;";
        document.cookie = "googtrans=/pt/" + lang + "; path=/; domain=" + domain + ";";
      }
      const select = document.querySelector(".goog-te-combo");
      if (select) {
        select.value = lang;
        select.dispatchEvent(new Event("change"));
      }
    } catch (e) {}
  }

  function initLanguageSwitcher() {
    const switcher = document.getElementById("lang-switcher");
    const btn = document.getElementById("lang-btn");
    const dropdown = document.getElementById("lang-dropdown");
    if (!switcher || !btn || !dropdown) return;

    btn.addEventListener("click", function (e) {
      e.stopPropagation();
      const isOpen = dropdown.classList.toggle("open");
      btn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });

    dropdown.querySelectorAll(".lang-option").forEach(opt => {
      opt.addEventListener("click", function (e) {
        e.stopPropagation();
        const selectedLang = this.getAttribute("data-lang");
        applyLanguage(selectedLang);
        dropdown.classList.remove("open");
        btn.setAttribute("aria-expanded", "false");
      });
    });

    document.addEventListener("click", function (e) {
      if (!switcher.contains(e.target)) {
        dropdown.classList.remove("open");
        btn.setAttribute("aria-expanded", "false");
      }
    });

    let savedLang = "pt";
    try {
      savedLang = localStorage.getItem("portfolio_user_lang") || "pt";
    } catch (e) {}
    applyLanguage(savedLang);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initLanguageSwitcher);
  } else {
    initLanguageSwitcher();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initMobileNav);
  } else {
    initMobileNav();
  }

  // ScrollSpy para atualizar o menu ativo conforme a seção visualizada
  const sections = document.querySelectorAll("section[id]");
  const navLinks = document.querySelectorAll("#navbar a[href^='#']");

  if (sections.length && navLinks.length && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const currentId = entry.target.getAttribute("id");
          navLinks.forEach((link) => {
            const href = link.getAttribute("href");
            if (href === "#" + currentId) {
              link.classList.add("active");
            } else {
              link.classList.remove("active");
            }
          });
        }
      });
    }, { rootMargin: "-70px 0px -50% 0px" });

    sections.forEach((sec) => observer.observe(sec));
  }
})();
