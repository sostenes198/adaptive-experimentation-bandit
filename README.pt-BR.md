[English](README.md) | **Português (Brasil)**

<img src="docs/assets/banner.pt-BR.png" alt="Experimentação adaptativa. Thompson Sampling, LinUCB, FastAPI, MLflow, RAG. Bandits contextuais com avaliação offline por replay, API de decisão auditável, ciclo de promoção e rollback e um assistente RAG." width="100%">

# Plataforma de Experimentação Adaptativa — Contextual Multi-Armed Bandits & MLOps

[![CI](https://github.com/sostenes198/adaptive-experimentation-bandit/actions/workflows/ci.yml/badge.svg)](https://github.com/sostenes198/adaptive-experimentation-bandit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Uma plataforma que decide, por cliente e por canal, qual oferta, mensagem ou próximo passo mostrar, usando **multi-armed
bandits contextuais** em vez de regras fixas ou testes A/B longos. Ela compara uma linha de base determinística com
**Thompson Sampling** (com warm start por um modelo de propensão em PyTorch) e **LinUCB**, avalia as políticas offline
antes de servir, expõe um **serviço FastAPI auditável** e cobre o ciclo de vida operacional: retreino, aprovação,
promoção, rollback, monitoramento de drift (PSI) e rastreamento no MLflow. Um **assistente RAG** (LangChain + Claude)
responde perguntas sobre as políticas comerciais e explica decisões passadas. A arquitetura-alvo em nuvem está descrita
para Azure com Terraform.

Todos os dados são sintéticos, construídos sobre o dataset público *Bank Marketing* do Kaggle para uma instituição
financeira fictícia. Nenhum dado real de cliente é usado. O projeto começou como desafio do Datathon 7MLET (Pós-Tech
FIAP) e foi refinado depois.

## Demo

![Demo em Streamlit: formulário de decisão e log de auditoria](docs/assets/streamlit-demo.gif)

Demo visual em Streamlit (vídeo: [`docs/assets/streamlit-demo.mp4`](docs/assets/streamlit-demo.mp4)). A CLI, o log de
auditoria e a suíte de testes aparecem abaixo (vídeo: [`docs/assets/cli-demo.mp4`](docs/assets/cli-demo.mp4)).

![Demo da CLI](docs/assets/cli-demo.gif)

## Resultados

Avaliação offline com replay por rejection sampling (cerca de 20 mil eventos registrados; detalhes em
[`reports/algorithm-comparison.md`](reports/algorithm-comparison.md)):

![Comparação de regret e recompensa entre as políticas](docs/assets/algorithm-comparison.png)

| Política                   | Regret médio | Recompensa média realizada |
|----------------------------|--------------|----------------------------|
| Linha de base determinística | 0.02677    | 0.1811                     |
| Thompson Sampling          | **0.02497**  | 0.1543                     |
| LinUCB                     | 0.02946      | 0.1388                     |

O Thompson Sampling tem o menor regret, mas a linha de base determinística tem a maior recompensa média realizada. As três
políticas ficam próximas, e o método de replay só aceita cerca de 17% dos eventos registrados, então as diferenças devem
ser lidas com cautela. Veja [`docs/model-card.md`](docs/model-card.md) e [`docs/system-card.md`](docs/system-card.md)
para escopo e limitações.

## O que funciona

- Pipeline de dados: ingestão do Kaggle, limpeza e notebook de EDA, mais catálogo sintético de ofertas, eventos e
  recompensas com atraso.
- Políticas: linha de base determinística, Thompson Sampling contextual e LinUCB.
- Avaliação offline: replay por rejection sampling, métricas de regret e um golden set de 22 casos de segurança.
- Serviço: FastAPI `POST /decide` (contrato oficial), `GET /health`, `POST /assistant/ask`, mais a linha de comando
  `bandit-cli` e uma demo em Streamlit.
- Ciclo de vida MLOps: `retrain -> approve -> promote -> (monitor-drift / rollback)` com registry versionado, critérios
  de promoção e rastreamento no MLflow.
- Governança: model card, system card, considerações de LGPD (no relatório técnico), contrato de serviço e arquitetura-alvo
  Azure (`infra/terraform/`).
- 116 testes automatizados e um workflow de CI (lint + testes).

O assistente LLM precisa de uma `ANTHROPIC_API_KEY`; todo o resto roda offline.

## Stack

Python 3.11+, PyTorch, pandas / NumPy, FastAPI, Streamlit, MLflow, LangChain + Anthropic Claude, sentence-transformers,
Terraform (Azure), Poetry, pytest, ruff, GitHub Actions.

## Como executar

```bash
git clone https://github.com/sostenes198/adaptive-experimentation-bandit.git
cd adaptive-experimentation-bandit
cp .env.example .env              # opcional: ANTHROPIC_API_KEY liga o assistente LLM
poetry install --with dev
poetry run poe lint
poetry run poe test               # 116 testes
```

```bash
# Pedir uma decisão pela CLI
poetry run bandit-cli decide --context '{"job":"admin.","age":35,"poutcome":"nonexistent","default":"no","previous":2}'

# Servir a API em http://127.0.0.1:8000 (Swagger UI em /docs)
poetry run poe serve

# Demo visual (Streamlit)
poetry run poe demo
```

```bash
curl -X POST http://localhost:8000/decide -H "Content-Type: application/json" \
  -d '{"job":"admin.","age":35,"poutcome":"nonexistent","default":"no","previous":2}'
```

![Demo do Swagger UI da API de decisão](docs/assets/swagger-demo.gif)

O contrato de requisição e resposta está documentado em [`docs/service-contract.md`](docs/service-contract.md). As
decisões são estocásticas (Thompson Sampling), então chamadas repetidas podem devolver braços diferentes (vídeo:
[`docs/assets/swagger-demo.mp4`](docs/assets/swagger-demo.mp4)).

| Comando                  | O que faz                                                 |
|--------------------------|-----------------------------------------------------------|
| `poetry run poe lint`    | `ruff check` em `src/` e `tests/`                         |
| `poetry run poe test`    | Roda a suíte do pytest                                    |
| `poetry run poe serve`   | FastAPI com reload em `http://127.0.0.1:8000`             |
| `poetry run poe demo`    | Demo em Streamlit (`streamlit_app/app.py`)                |

## Ciclo de vida MLOps

As políticas são retreinadas, aprovadas, promovidas e revertidas pelo `bandit-cli`; cada passo atualiza
`models/registry/manifest.json` e o artefato `.joblib` da política. O fluxo é obrigatório:

```
retrain  ->  approve  ->  promote  ->  (monitor-drift / rollback)
```

```bash
poetry run bandit-cli policy-status                                   # versão ativa, histórico, candidatos
poetry run bandit-cli retrain --algorithm thompson_sampling --prior-strength 4.0 --seed 2 --notes "hipótese"
poetry run bandit-cli approve --version-id <VERSION_ID> --approver "Seu Nome" --reason "motivo"
poetry run bandit-cli promote --version-id <VERSION_ID>
poetry run bandit-cli rollback                                        # ou: --to <VERSION_ID>
poetry run bandit-cli monitor-drift --candidate-version <VERSION_ID>  # PSI nas features + regressão de regret
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db          # http://localhost:5000
```

Um candidato só pode ser aprovado automaticamente quando mantém a taxa de segurança do golden set em 100%, tem
`mean_regret <= 0.03` e não é mais de 10% pior que a política ativa; candidatos reprovados precisam de um `--override`
explícito, registrado de forma permanente. O passo a passo completo (com saída real dos comandos) está em
[`docs/mlops-lifecycle.md`](docs/mlops-lifecycle.md).

O backend SQLite do MLflow (`mlflow.db`) e o log de auditoria das decisões (`logs/decisions.jsonl`) são gerados em tempo
de execução e não são versionados.

## Estrutura do projeto

```
src/bandit_platform/
  data/          # ingestão e limpeza do Kaggle
  synthetic/     # catálogo de ofertas, eventos e recompensas com atraso
  policies/      # linha de base, Thompson Sampling contextual (warm start), LinUCB
  evaluation/    # simulação de replay offline, métricas, golden set
  service/       # FastAPI, contrato de decisão, política ativa, log de auditoria
  assistant/     # assistente LLM/RAG (LangChain + Claude)
  mlops/         # registry de políticas, critérios de promoção, drift, rastreamento MLflow
  cli.py         # ponto de entrada do bandit-cli
streamlit_app/   # demo visual
data/            # dados processados, enriquecimento sintético, documentos de política (RAG), golden set
notebooks/       # EDA
reports/         # relatórios técnicos (dados, avaliação, comparação de algoritmos, relatório final)
docs/            # contrato de serviço, arquitetura Azure, ciclo de vida MLOps, model/system cards; assets/ tem as mídias do README
infra/terraform/ # infraestrutura como código da arquitetura-alvo Azure
models/registry/ # políticas treinadas versionadas (manifest.json + .joblib)
tools/           # geradores dos gráficos do README
tests/           # suíte do pytest
```

## Decisões técnicas

- **Replay por rejection sampling** para a avaliação offline (Li et al., 2011): não enviesado porque a política de log é
  uniformemente aleatória, ao custo de descartar cerca de 83% dos eventos.
- **Thompson Sampling com warm start por propensão** para lidar com o cold start, com uma linha de base determinística
  como referência que nenhum candidato pode piorar.
- **Segurança primeiro:** uma guarda de adequação (suitability) pode substituir o braço escolhido
  (`reason_code = suitability_override`), e o golden set precisa ficar em 100% de segurança para qualquer promoção.
- **Auditabilidade:** toda decisão é registrada com ID, versão da política e contexto; o assistente consegue explicar
  uma decisão passada a partir desse registro.
- O raciocínio e as alternativas consideradas estão em [`reports/technical-report.md`](reports/technical-report.md) e
  [`docs/architecture-azure.md`](docs/architecture-azure.md).

## Status e próximos passos

O núcleo do sistema (dados, políticas, avaliação, serviço, ciclo de vida MLOps, documentos de governança) está completo e
coberto por testes. A arquitetura Azure é desenho mais Terraform; ela não foi implantada. Próximos passos possíveis:
experimentação online com logs de tráfego real, estimadores off-policy de menor variância (IPS / doubly robust) e a
publicação das imagens de container referenciadas em `infra/terraform/variables.tf`.

## Licença

MIT, veja [`LICENSE`](LICENSE).
