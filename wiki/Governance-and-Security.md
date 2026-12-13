# Governance and security
| Risk | Control | Where | Tested |
|---|---|---|---|
| Indirect prompt injection via search results | Drop instruction-like titles/snippets, non-http(s) URLs, blocked hosts; strip control and bidi characters; fence evidence as data | `governance.py`, `research_node` | `tests/test_governance.py`, `test_backend_wiring.py` |
| Hallucinated citations | Remove links not in the evidence set | `enforce_citations`, `worker_node` | yes |
| Cost abuse on `/api/run` | Optional API key (constant-time compare) + per-client rate limit | `api_guard.py`, `app.py` | `tests/test_api.py` |
| Path traversal on download | Run-id allow-list (already present) | `app.py` | yes |
| Demo run at import | Moved under `__main__` | `backend.py` | `test_import_has_no_side_effects...` |
| Secrets | `.env` ignored; gitleaks in CI; Secrets Manager / Render `sync:false` | CI, Terraform | CI |

## Limits
- Pattern-based screening is a first layer, not a guarantee: paraphrased or non-English injections can pass. Keep architectural controls (fenced data, citation enforcement, no tools with side effects).
- The in-memory rate limiter is per process; use the load balancer or a shared store when scaling out. Behind a proxy, the client address is the proxy unless you configure forwarded headers.
- The API has no user accounts.
