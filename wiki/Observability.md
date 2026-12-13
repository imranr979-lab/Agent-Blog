# Observability
Metrics at `/metrics`: `blog_runs_total{outcome=started|unauthorized|rate_limited}`, `blog_evidence_dropped_total{reason}`, `blog_citations_removed_total`. Rules: `infra/observability/alert-rules.yaml`.

| Alert | First checks |
|---|---|
| RunSpike / RateLimiting / UnauthorizedRuns | Who is calling `/api/run`; rotate `BLOG_API_KEY`; check logs |
| EvidenceInjectionAttempts | Which hosts were dropped (log line `evidence dropped`); add to `BLOG_BLOCKED_DOMAINS` |
| UnverifiedCitationsRemoved | Prompts or model drift; inspect a sample run |
| BlogTargetDown | Health `/api/health`, database connectivity |
Not instrumented yet: per-node latency and token cost (add spans or LangSmith).
