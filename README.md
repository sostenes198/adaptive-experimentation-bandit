**English** | [Português (Brasil)](README.pt-BR.md)

<img src="docs/assets/banner.png" alt="Adaptive experimentation. Thompson Sampling, LinUCB, FastAPI, MLflow, RAG. Contextual bandits with offline replay evaluation, an auditable decision API, a promote and rollback lifecycle and a RAG assistant." width="100%">

# Adaptive Experimentation Platform — Contextual Multi-Armed Bandits & MLOps

[![CI](https://github.com/sostenes198/adaptive-experimentation-bandit/actions/workflows/ci.yml/badge.svg)](https://github.com/sostenes198/adaptive-experimentation-bandit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A platform that decides, per customer and per channel, which offer, message or next step to show, using **contextual
multi-armed bandits** instead of fixed rules or long A/B tests. It compares a deterministic baseline with **Thompson
Sampling** (warm-started by a PyTorch propensity model) and **LinUCB**, evaluates them offline before serving, exposes an
**auditable FastAPI service**, and covers the operational lifecycle: retraining, approval, promotion, rollback, drift
monitoring (PSI) and MLflow tracking. A **RAG assistant** (LangChain + Claude) answers questions about commercial
policies and explains past decisions. The target cloud architecture is described for Azure with Terraform.

All data is synthetic, built on top of the public Kaggle *Bank Marketing* dataset for a fictional financial institution.
No real customer data is used. The project started as a Datathon 7MLET (Pos-Tech FIAP) challenge and was refined
afterwards.

## Demo

![Streamlit demo: decision form and audit log](docs/assets/streamlit-demo.gif)

Visual demo in Streamlit (video: [`docs/assets/streamlit-demo.mp4`](docs/assets/streamlit-demo.mp4)). The CLI, the audit
log and the test suite are shown below (video: [`docs/assets/cli-demo.mp4`](docs/assets/cli-demo.mp4)). The Streamlit UI
labels are in Portuguese.

![CLI demo](docs/assets/cli-demo.gif)

## Results

Offline evaluation with rejection-sampling replay (about 20k logged events; details in
[`reports/algorithm-comparison.md`](reports/algorithm-comparison.md)):

![Regret and reward comparison across policies](docs/assets/algorithm-comparison.png)

| Policy                   | Mean regret | Mean realized reward |
|--------------------------|-------------|----------------------|
| Deterministic baseline   | 0.02677     | 0.1811               |
| Thompson Sampling        | **0.02497** | 0.1543               |
| LinUCB                   | 0.02946     | 0.1388               |

Thompson Sampling has the lowest regret, but the deterministic baseline has the highest mean realized reward. The three
policies are close and the replay method only accepts about 17% of logged events, so differences should be read with
caution. See [`docs/model-card.md`](docs/model-card.md) and [`docs/system-card.md`](docs/system-card.md) for scope and
limitations.

## What works

- Data pipeline: Kaggle ingestion, cleaning and EDA notebook, plus synthetic offer catalog, events and delayed rewards.
- Policies: deterministic baseline, contextual Thompson Sampling and LinUCB.
- Offline evaluation: rejection-sampling replay, regret metrics and a golden set of 22 safety cases.
- Service: FastAPI `POST /decide` (official contract), `GET /health`, `POST /assistant/ask`, plus the `bandit-cli`
  command line and a Streamlit demo.
- MLOps lifecycle: `retrain -> approve -> promote -> (monitor-drift / rollback)` with a versioned registry, promotion
  criteria and MLflow tracking.
- Governance: model card, system card, LGPD considerations (in the technical report), service contract and Azure target architecture (`infra/terraform/`).
- 116 automated tests and a CI workflow (lint + tests).

The LLM assistant needs an `ANTHROPIC_API_KEY`; everything else runs offline.

## Tech stack

Python 3.11+, PyTorch, pandas / NumPy, FastAPI, Streamlit, MLflow, LangChain + Anthropic Claude, sentence-transformers,
Terraform (Azure), Poetry, pytest, ruff, GitHub Actions.

## Getting started

```bash
git clone https://github.com/sostenes198/adaptive-experimentation-bandit.git
cd adaptive-experimentation-bandit
cp .env.example .env              # optional: ANTHROPIC_API_KEY enables the LLM assistant
poetry install --with dev
poetry run poe lint
poetry run poe test               # 116 tests
```

```bash
# Get a decision from the CLI
poetry run bandit-cli decide --context '{"job":"admin.","age":35,"poutcome":"nonexistent","default":"no","previous":2}'

# Serve the API at http://127.0.0.1:8000 (Swagger UI at /docs)
poetry run poe serve

# Visual demo (Streamlit)
poetry run poe demo
```

```bash
curl -X POST http://localhost:8000/decide -H "Content-Type: application/json" \
  -d '{"job":"admin.","age":35,"poutcome":"nonexistent","default":"no","previous":2}'
```

![Swagger UI demo of the decision API](docs/assets/swagger-demo.gif)

The request/response contract is documented in [`docs/service-contract.md`](docs/service-contract.md). Decisions are
stochastic (Thompson Sampling), so repeated calls can return different arms (video:
[`docs/assets/swagger-demo.mp4`](docs/assets/swagger-demo.mp4)).

| Command                  | What it does                                              |
|--------------------------|-----------------------------------------------------------|
| `poetry run poe lint`    | `ruff check` on `src/` and `tests/`                       |
| `poetry run poe test`    | Run the pytest suite                                      |
| `poetry run poe serve`   | FastAPI with reload on `http://127.0.0.1:8000`            |
| `poetry run poe demo`    | Streamlit demo (`streamlit_app/app.py`)                   |

## MLOps lifecycle

Policies are retrained, approved, promoted and rolled back through `bandit-cli`; every step updates
`models/registry/manifest.json` and the `.joblib` policy artifact. The flow is mandatory:

```
retrain  ->  approve  ->  promote  ->  (monitor-drift / rollback)
```

```bash
poetry run bandit-cli policy-status                                   # active version, history, candidates
poetry run bandit-cli retrain --algorithm thompson_sampling --prior-strength 4.0 --seed 2 --notes "hypothesis"
poetry run bandit-cli approve --version-id <VERSION_ID> --approver "Your Name" --reason "why"
poetry run bandit-cli promote --version-id <VERSION_ID>
poetry run bandit-cli rollback                                        # or: --to <VERSION_ID>
poetry run bandit-cli monitor-drift --candidate-version <VERSION_ID>  # PSI on features + regret regression
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db          # http://localhost:5000
```

A candidate is only auto-approvable when it keeps the golden-set safety rate at 100%, has `mean_regret <= 0.03` and is
no more than 10% worse than the active policy; failing candidates need an explicit, permanently recorded `--override`.
The full walkthrough (with real command output) is in [`docs/mlops-lifecycle.md`](docs/mlops-lifecycle.md).

The MLflow SQLite backend (`mlflow.db`) and the decision audit log (`logs/decisions.jsonl`) are generated at runtime and
are not versioned.

## Project layout

```
src/bandit_platform/
  data/          # Kaggle ingestion and cleaning
  synthetic/     # offer catalog, events and delayed rewards
  policies/      # baseline, contextual Thompson Sampling (warm start), LinUCB
  evaluation/    # offline replay simulation, metrics, golden set
  service/       # FastAPI, decision contract, active policy, audit log
  assistant/     # LLM/RAG assistant (LangChain + Claude)
  mlops/         # policy registry, promotion criteria, drift, MLflow tracking
  cli.py         # bandit-cli entry point
streamlit_app/   # visual demo
data/            # processed data, synthetic enrichment, policy docs (RAG), golden set
notebooks/       # EDA
reports/         # technical reports (data, evaluation, algorithm comparison, final report)
docs/            # service contract, Azure architecture, MLOps lifecycle, model/system cards; assets/ has README media
infra/terraform/ # Infrastructure as code for the Azure target architecture
models/registry/ # versioned trained policies (manifest.json + .joblib)
tools/           # README chart generators
tests/           # pytest suite
```

## Technical decisions

- **Rejection-sampling replay** for offline evaluation (Li et al., 2011): unbiased because the logging policy is
  uniformly random, at the cost of discarding about 83% of events.
- **Thompson Sampling with a propensity warm start** to cope with cold start, with a deterministic baseline as the
  reference every candidate must not regress against.
- **Safety first:** a suitability guard can override the chosen arm (`reason_code = suitability_override`), and the
  golden set must stay at 100% safety for any promotion.
- **Auditability:** every decision is logged with an ID, policy version and context; the assistant can explain a past
  decision from that record.
- The reasoning and alternatives considered are in [`reports/technical-report.md`](reports/technical-report.md) and
  [`docs/architecture-azure.md`](docs/architecture-azure.md).

## Status and future work

The core system (data, policies, evaluation, service, MLOps lifecycle, governance docs) is complete and covered by
tests. The Azure architecture is design plus Terraform; it has not been deployed. Possible next steps: online
experimentation with real traffic logs, off-policy estimators with lower variance (IPS / doubly robust), and publishing
the container images referenced in `infra/terraform/variables.tf`.

## License

MIT, see [`LICENSE`](LICENSE).
