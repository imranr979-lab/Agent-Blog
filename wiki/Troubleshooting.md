# Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `DATABASE_URL is missing` on import | Postgres checkpointer needs it | Set it, or `CHECKPOINTER=memory` for local tests |
| 401 on `/api/run` | `BLOG_API_KEY` is set | Send `X-API-Key` |
| 429 on `/api/run` | Rate limit | Wait or raise `BLOG_RATE_LIMIT_PER_MIN` |
| Evidence list empty | All results screened out, or Tavily failed | Check logs for `evidence screening` / `Search failed` |
| Links show `[unverified source removed]` | Model cited a URL outside the evidence | Expected; improve research queries or the prompt |
| Server start used to spend tokens | Old import-time demo run | Fixed: runner only runs via `python backend.py` |
