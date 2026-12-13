# Architecture
## Workflow
![Workflow](https://raw.githubusercontent.com/imranr979-lab/Agent-Blog/main/Architecture/workflow.png)

| Node | Role |
|---|---|
| router | Chooses `closed_book`, `hybrid` or `open_book` and research queries |
| research | Tavily search (plus optional governed internal KB), screened by `governance.screen_results` |
| orchestrator | Structured `Plan` of 5-9 sections; evidence is passed fenced as untrusted data |
| worker (fan-out via `Send`) | Writes one section; `enforce_citations` strips non-evidence links when citations are required |
| reducer subgraph | Merge, decide images, generate and place images |

State is checkpointed in PostgreSQL (`PostgresSaver`); tests use `CHECKPOINTER=memory`.

## Platform
![Platform](https://raw.githubusercontent.com/imranr979-lab/Agent-Blog/main/Architecture/platform.png)
