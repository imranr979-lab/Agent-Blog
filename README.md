# Agent-Blog

A governed multi-agent platform that researches a topic and writes a source-backed blog post, with images, in minutes. Orchestrator-worker multi-agent blog writer (LangGraph, FastAPI, PostgreSQL) with governance controls. 

## Business overview

**The problem.** Teams need accurate, well-sourced technical content at a pace writers cannot sustain. Unreviewed AI drafting is fast but risky: invented facts, links that lead nowhere, text injected through web pages, and uncontrolled spend on model calls.

**The solution.** Agent-Blog turns a topic into a structured blog post. A router decides whether the topic needs live research. Specialized agents plan the outline, write each section in parallel, check every citation and generate supporting diagrams. The result is a Markdown post with images and a download link.

**Why it is trustworthy**

- **Sources are verified.** A link survives only if it came from the evidence the agents actually retrieved. Everything else is removed before publication.
- **Untrusted content is contained.** Web results are screened for malicious instructions, and the remaining text is handed to the model as data, not as commands.
- **Spend is controlled.** The run endpoint can require an API key and enforces a per-client rate limit, because every run makes many paid model calls.
- **Private knowledge stays private.** An optional internal knowledge base applies tenant and group access rules before any ranking, so one team's documents never reach another team's post.
- **Operations are visible.** Runs, rejections, dropped evidence and removed citations are exported as metrics with alert rules.

**Who it is for.** Content, developer-relations and engineering teams that publish technical writing and need a repeatable, auditable process. It is also a reference implementation of production practices for agentic AI: governance, evaluation hooks, observability and infrastructure as code.


![Workflow](Architecture/workflow.png)

## What changed in this version (governance, safety, platform)
| Gap found in review | Change |
|---|---|
| Importing `backend.py` ran a **full, billable blog generation** (the demo runner was at module level, so every `uvicorn app:app` start executed it) | Runner moved under `if __name__ == "__main__":`; `CHECKPOINTER=memory` option for tests |
| Web search text went straight into prompts (indirect prompt injection) | `governance.screen_results` drops bad URLs, blocked hosts and instruction-like text; evidence is fenced as untrusted data in prompts |
| "Only cite Evidence URLs" was only a prompt request | `governance.enforce_citations` removes links outside the evidence set when citations are required |
| `/api/run` was open and unlimited (each call spends LLM money) | Optional `X-API-Key` (`BLOG_API_KEY`) and per-client rate limit (`api_guard.py`) |
| Governed-RAG design existed only as essays | `governed_rag/`: tenant + group ACL before ranking, quarantine at ingest, versioned re-ingest, tested; `schema.sql` (pgvector + row-level security) is the target design (template) |
| No tests, CI, container or IaC | 29 key-free tests, CI, Dockerfile, compose, Render blueprint, AWS Terraform, Prometheus rules |

## Platform architecture
![Platform](Architecture/platform.png)

Sources: [`Architecture/workflow.mmd`](Architecture/workflow.mmd), [`Architecture/platform.mmd`](Architecture/platform.mmd).

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # ANTHROPIC_API_KEY, TAVILY_API_KEY, GOOGLE_API_KEY, DATABASE_URL
python app.py            # http://127.0.0.1:8000
```
Tests need no keys: `CHECKPOINTER=memory ANTHROPIC_API_KEY=dummy pytest -q`.
Local stack with Postgres, Prometheus and Grafana: `docker compose up --build`.

## Configuration
| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY`, `TAVILY_API_KEY`, `GOOGLE_API_KEY` | LLM, web search, image generation |
| `DATABASE_URL` | PostgreSQL for LangGraph checkpoints (`sslmode=require` added if missing) |
| `CHECKPOINTER` | `postgres` (default) or `memory` (tests only) |
| `BLOG_API_KEY` | When set, `/api/run` requires header `X-API-Key` |
| `BLOG_RATE_LIMIT_PER_MIN` | Runs per client per minute (default 5, 0 disables) |
| `BLOG_BLOCKED_DOMAINS` | Comma-separated hosts excluded from research |
| `BLOG_KB_DIR`, `BLOG_TENANT`, `BLOG_KB_GROUPS` | Optional governed internal knowledge (`.md`/`.txt` files) |

## Observability
`GET /metrics` (Prometheus): `blog_runs_total{outcome}`, `blog_evidence_dropped_total{reason}`, `blog_citations_removed_total`. Alert rules in `infra/observability/alert-rules.yaml` (run spikes, repeated 401/429, injection attempts, unverified citations, target down). Block `/metrics` from the public internet (the Terraform listener rule does).

## Deployment
- **Render:** `render.yaml` (web service + PostgreSQL, deploys only after checks pass).
- **AWS:** `infra/terraform/aws` (ECS Fargate, ALB, RDS, Secrets Manager, CloudWatch alarms, GitHub OIDC role).
- **Status:** Terraform, Render blueprint and compose were syntax-checked only, never applied or run here; CI runs `terraform validate`, `promtool` and a container health check.

## Governed retrieval, honestly
`governed_rag/` is an in-memory, lexical reference implementation of the retrieval contract: ACL filter before ranking, tenant isolation, quarantine, versioning (tested). It has no embeddings or Postgres storage yet. The app has no user login, so tenant and groups come from deployment configuration, not from a signed-in user.

## Notes
The essays in this repo (`*.md`) are design write-ups; version-specific claims in them were not re-verified, so check them against current release notes before quoting.

## License
See [LICENSE](LICENSE).
