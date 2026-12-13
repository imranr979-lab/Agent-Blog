# Testing and CI
```bash
CHECKPOINTER=memory ANTHROPIC_API_KEY=dummy pytest -q     # 29 tests, no network, no keys
```
`.github/workflows/ci.yml`: lint, tests, gitleaks (full history), Docker build + health check, and on pull requests `terraform validate` and `promtool check rules`.
