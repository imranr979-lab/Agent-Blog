# From Pilot to Production: Governing and Securing Agentic AI and RAG Systems

## Why pilots break in production: the demo-to-production gap

A pilot works because it rests on assumptions nobody writes down. It usually has one user, a curated document set, and tools that only read. Production removes all three. Multi-tenant access means one retrieval index serves many identities. Sources are ungoverned, with wikis, tickets, and shared drives carrying stale permissions. Tools have side effects, so a bad decision becomes a changed record, not just a wrong answer on screen. Enterprise RAG guidance makes the same point about access control and data preparation ([Source](https://www.cybage.com/blog/rag-in-production-engineering-trust-access-control-and-accuracy-at-enterprise-scale)).

These gaps map to concrete failure modes:

- **Over-broad retrieval.** The index returns chunks the requesting user should never see, and the model summarizes them confidently. Filter at retrieval time, not in the prompt.
- **Excessive agency.** OWASP lists this as LLM06 in its 2025 Top 10 for LLM Applications ([Source](https://owasp.github.io/www-project-top-10-for-large-language-model-applications/assets/PDF/OWASP-Top-10-for-LLMs-v2025.pdf)). A read-only pilot tool becomes a write-capable production tool, often without a scope review.
- **Unlogged tool calls.** If you cannot reconstruct which tool ran, with which arguments, for which user, you cannot debug or audit an incident.

Run this audit on your pilot. Score each item 0 (no), 1 (partial), or 2 (yes):

1. Does every retrieval call carry the end user's identity and apply ACL filters?
2. Does each tool have an explicit allowlist and a least-privilege scope?
3. Are write actions gated by approval or a policy check?
4. Is every tool call logged with user, arguments, result, and timestamp?
5. Do you know which sources are authoritative and who owns them?
6. Is there a tested kill switch for the agent?

A total under 9 means the pilot is not production-ready, regardless of answer quality.

Governance gets deferred because pilots are judged on answer quality, and access controls look like friction. The cost appears later. Identity has to flow through every retrieval path and tool. Logs need a schema that did not exist. Permissions in source systems may be wrong, so they must be cleaned before filtering means anything. Guardrail guidance generally treats enforcement as infrastructure rather than prompt text ([Source](https://www.guild.ai/glossary/ai-guardrails)). Retrofitting that infrastructure into a running system costs far more than building it in at the start.

## Threat model for agents and RAG: the attack surface you actually have

A pilot usually has one user group, one index, and one tool that nobody worries about. A production agentic RAG system has several places where untrusted text can change what the system does. Start by naming those places, then pick controls. Agent governance guidance generally follows this order: identify autonomous actions, their permissions, and their boundaries first ([Source](https://labs.cloudsecurityalliance.org/research/governance-nist-ai-agent-standards-agentic-governance-v1-csa)).

### Draw the trust boundaries

Treat each arrow in your architecture as a point where data changes trust level:

- **User input → orchestrator.** Untrusted. Assume it is adversarial.
- **Retrieved documents → model context.** Untrusted, even when the source is your own wiki. Anyone who can edit a source document can write into the prompt.
- **Tool results → model context.** Untrusted. An API response, a scraped page, or an email body is data, not instructions.
- **Model output → tools.** The model is not a principal. Its output is a proposed action that must pass policy checks.
- **Tools → downstream systems.** This is where credentials and side effects live. Least privilege applies here most strictly.

### Enumerate prompt injection paths

**Direct injection** is a user typing instructions to override the system prompt or request disallowed actions. Teams usually test this first.

**Indirect injection** is the bigger risk in RAG. An attacker plants instructions in a document, ticket, web page, or tool response that the retriever later pulls into context. The user never typed anything malicious. Guardrail guidance treats agent inputs from external content as a distinct risk class ([Source](https://www.guild.ai/glossary/ai-guardrails)).

### Classify risks against OWASP

Use the **OWASP Top 10 for LLM Applications (2025)** as the baseline for application-level risks ([Source](https://owasp.github.io/www-project-top-10-for-large-language-model-applications/assets/PDF/OWASP-Top-10-for-LLMs-v2025.pdf)). Use the **OWASP Top 10 for Agentic Applications (2026)** for risks tied to autonomous tool use ([Source](https://genai.owasp.org/download/50592?tmstv=1754459367)). Tag each threat in your model with list IDs so reviews and audits share vocabulary. Secondary summaries vary in how they map categories, so verify against the primary text.

### Identify data leakage paths

- **Vector store contents.** Chunks inherit the sensitivity of their source. Store the access control metadata with each chunk, not only with the parent document ([Source](https://www.okta.com/identity-101/what-is-rag-in-ai)).
- **Query logs.** Prompts and retrieved chunks often land in traces and analytics tools with weaker access controls than the primary store.
- **Embeddings of sensitive data.** Embeddings are not anonymized. Treat them with the same classification as the source text, including when a third-party embedding API is involved.
- **Cross-tenant retrieval.** A shared index with a missing or post-hoc filter returns another customer's chunks. Derive the tenant filter from the authenticated session at query time, never from model-generated arguments ([Source](https://www.cybage.com/blog/rag-in-production-engineering-trust-access-control-and-accuracy-at-enterprise-scale)).

### What to write down

Before you design controls, record four things: assets (indexes, credentials, logs, actions), trust boundaries, attack paths for each boundary, and an owner for each path. A threat model that fits on one page and names owners is more useful than a long catalog of attacks.


> **[IMAGE GENERATION FAILED]** Figure 1: Trust boundaries in an agentic RAG system. Each arrow marks a point where data changes trust level and needs a control.
>
> **Alt:** Diagram of an agentic RAG architecture showing trust boundaries between user input, orchestrator, retrieved documents, tool results, model output, tools, and downstream systems
>
> **Prompt:** Clean technical flow diagram, white background, labeled boxes and arrows: User input -> Orchestrator (LLM agent) -> Retriever (ACL-filtered vector store) and Tool layer -> Downstream systems. Retrieved documents and tool results feed back into model context. Mark each arrow with a red dashed trust-boundary line and a small label: 'untrusted', 'policy check', 'least-privilege credential'. Minimal style, sans-serif labels, no decorative elements.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 14h1m20.12572852s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '50480s'}]}}


## Identity and least privilege: authorizing retrieval and tool calls

An agent should never be able to do more than the user who invoked it. A common pilot failure is routing every retrieval and tool call through a shared service account. The agent then becomes a privilege-escalation path, and your audit logs record the service account instead of the person who asked.

**Propagate the end user's identity.** Use on-behalf-of (OBO) tokens or an equivalent delegated credential so downstream systems see the human principal. Pass the token from the request context into each retrieval and tool invocation. Do not place it in the prompt or in long-lived agent memory.

**Filter at query time, inside the vector store.** Filtering after generation is too late. The model has already seen restricted text and can paraphrase it into an answer. Build the ACL predicate from the verified principal and apply it in the search itself, so unauthorized chunks never leave the index.

```python
def retrieve(query_vec, user: Principal, k: int = 5):
    # Built from the verified identity, never from model output.
    acl = {"$or": [
        {"allowed_groups": {"$in": user.groups}},
        {"allowed_users": {"$in": [user.id]}},
    ]}
    return vector_store.search(query_vec, top_k=k, filter=acl)  # adapt to your store's filter syntax

TOOLS = {
    "search_tickets": {"kind": "read",  "scope": "tickets.read"},
    "close_ticket":   {"kind": "write", "scope": "tickets.write"},
}

def invoke_tool(name, args, user, issuer):
    tool = TOOLS[name]
    if not user.has_scope(tool["scope"]):
        raise PermissionError(f"{user.id} lacks {tool['scope']}")
    if tool["kind"] == "write" and needs_approval(name, args):
        return {"status": "pending_approval"}
    token = issuer.mint(user.id, scope=tool["scope"], ttl_seconds=300)
    return run_tool(name, args, token)
```

**Split tools into read and write, and scope each one.** Give every tool its own credential with the narrowest scope it needs. Use short-lived tokens, on the order of minutes, so a leaked token has a small window. Read-only tools should never share a token with write tools.

**Require human approval for high-impact actions.** Define explicit thresholds in code: any delete, any external send, any write above a monetary or record-count limit, and any bulk operation. Bind each approval to a hash of the exact arguments, so the approver sees what will run and the agent cannot change parameters after sign-off. Approvals should expire.

**Keep authorization in code, not the system prompt.** A system prompt saying "never delete records without confirmation" is advisory. Prompt injection can override it, and the model can simply ignore it. The `invoke_tool` check above holds regardless of what the model generates. Use the prompt for behavior guidance and the code path for enforcement.

**Edge cases and failure modes:**
- Group membership changes mid-session. Re-check entitlements per call, not once per conversation.
- Documents inherit ACLs from source systems that may lag. Treat stale ACL sync as a security defect, not a freshness issue.
- Empty filters: a bug that drops the ACL clause returns everything. Fail closed when the filter is missing.

**Observability tips:** Log the principal, tool name, scope requested, filter applied, and decision for every call. Alert on spikes in denials, which often signal prompt injection attempts, and on any retrieval that returns zero results for a principal who normally gets results.


> **[IMAGE GENERATION FAILED]** Figure 2: Authorization path for a tool call. Enforcement happens in code before any credential is issued, regardless of what the model generated.
>
> **Alt:** Flowchart of authorization steps for an agent tool call including scope check, approval gate, and short-lived token minting
>
> **Prompt:** Clean vertical flowchart, white background, sans-serif labels: Model proposes tool call -> Verify user principal from session -> Check tool scope (deny if missing) -> Is write or high-impact? -> yes: Human approval bound to argument hash (expires) -> no or approved: Mint short-lived token (minutes TTL) -> Execute tool -> Log principal, tool, scope, filter, decision. Show 'Deny' exit branches in red. Minimal style.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 14h1m19.87739625s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '50479s'}]}}


## MWE: a policy gate for tool calls and ACL-filtered retrieval

This sketch covers two controls that pilots often skip: checking every tool call before it runs, and filtering retrieval by the caller's groups before ranking. It uses only the Python standard library. Run it with Python 3.9 or later.

### 1. Tool policy table

Each tool gets an explicit row: the scopes it requires, a risk tier, and whether a human must approve the call. Unknown tools are denied by default.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class ToolPolicy:
    scopes: frozenset[str]
    risk: str            # "low" | "medium" | "high"
    needs_approval: bool
    args: dict           # arg name -> expected Python type

POLICY = {
    "search_docs": ToolPolicy(frozenset({"docs:read"}), "low", False, {"query": str}),
    "create_ticket": ToolPolicy(frozenset({"tickets:write"}), "medium", True,
                                {"title": str, "body": str}),
}

class PolicyError(Exception):
    pass

def gate_tool_call(user_scopes: set[str], name: str, args: dict, approved: bool = False) -> None:
    policy = POLICY.get(name)
    if policy is None:
        raise PolicyError(f"unknown tool: {name}")
    if not policy.scopes <= user_scopes:
        raise PolicyError(f"missing scopes for {name}")
    if set(args) != set(policy.args):
        raise PolicyError(f"unexpected or missing args for {name}")
    for key, typ in policy.args.items():
        if not isinstance(args[key], typ):
            raise PolicyError(f"bad type for argument '{key}'")
    if policy.needs_approval and not approved:
        raise PolicyError(f"{name} requires human approval")
```

### 2. ACL-filtered retrieval

Each chunk carries group metadata set at ingest time. The filter runs before ranking, so restricted chunks never enter the candidate set. Filtering after ranking leaks information through result counts and ordering.

```python
@dataclass(frozen=True)
class Chunk:
    text: str
    groups: frozenset[str]

INDEX = [
    Chunk("Q3 layoff plan draft for review", frozenset({"hr-leads"})),
    Chunk("Public onboarding guide for new hires", frozenset({"everyone"})),
]

def score(query: str, text: str) -> float:
    q, t = set(query.lower().split()), set(text.lower().split())
    return len(q & t) / max(len(q | t), 1)

def retrieve(user_groups: set[str], query: str, k: int = 3) -> list[str]:
    visible = [c for c in INDEX if c.groups & user_groups]  # ACL pre-filter
    ranked = sorted(visible, key=lambda c: score(query, c.text), reverse=True)
    return [c.text for c in ranked[:k]]
```

### 3. Test: near-duplicate queries

The test uses the restricted chunk's exact text as the query, which is the hardest case for a similarity-only system.

```python
def test_low_priv_cannot_retrieve_restricted_near_duplicate():
    restricted = INDEX[0].text
    results = retrieve({"everyone"}, restricted + " please")
    assert all("layoff" not in r.lower() for r in results)

def test_gate_rejects_missing_scope():
    try:
        gate_tool_call({"docs:read"}, "create_ticket",
                       {"title": "t", "body": "b"}, approved=True)
    except PolicyError:
        return
    raise AssertionError("expected scope rejection")

if __name__ == "__main__":
    test_low_priv_cannot_retrieve_restricted_near_duplicate()
    test_gate_rejects_missing_scope()
    print("all checks passed")
```

### Limitations

This sketch does not replace network egress controls or sandboxing. A gated tool that runs with ambient credentials can still exfiltrate data, and a retrieval filter does not stop a model from reproducing content it was shown earlier in a session. Treat the gate as one layer in a defense-in-depth design.

**Debugging tip:** log every gate decision with the user, tool, argument keys (not values, to avoid storing sensitive data), and the reason for denial. Denial spikes usually indicate a policy-table drift or a prompt that is pushing the agent toward tools it should not reach.

## Observability and governance: audit trails, drift, and interrupt conditions

If you cannot reconstruct why an agent acted, you cannot govern it. Every retrieval, tool call, and decision should be traceable, and defined anomalies should halt the system or page a human.

### Log one structured trace per request

Emit one trace record per request that links the whole chain:

- **User ID** (pseudonymous where possible) and session ID.
- **Retrieved chunk IDs** and the **ACL version** each chunk was checked against. Without the ACL version, you cannot prove what the user was allowed to see at that moment.
- **Tool calls** with name, timestamp, and arguments hashed or redacted. When you need to correlate identifiers such as account IDs, use a keyed HMAC so raw values stay out of logs.
- **Final output**, plus prompt template and model identifiers.

Edge case: retries and streaming. Log each attempt under a shared request ID, or your counts will double-count.

### Define behavioral metrics

Infrastructure metrics show that the service is up. Behavioral metrics show whether the agent is behaving:

- **New tool usage:** tools invoked that never appear in the agent's baseline.
- **Authorization denials** per session.
- **Retrieval hit rate on restricted sources:** how often restricted collections are returned before filtering. A rising rate points to a filter bug or a query pattern probing for data.
- **Tool call frequency** per session, compared against a rolling baseline.

Drift usually appears here first. Keep baselines per agent version, because a prompt change legitimately shifts tool use.

### Set interrupt conditions and alerting

Interrupts should be explicit, deterministic, and owned:

- Halt the session after N denied tool calls. Start with a small N and tune it from data.
- Require approval when a previously unused tool is invoked for a high-impact action.
- Page the security owner on restricted-source hits, and the platform owner on frequency spikes.

Define what the agent does while waiting (queue, refuse, or fall back to read-only) and how a halt is released. Interrupts without owners become noise that people silence.

### Apply privacy controls to logs

Traces contain prompts and retrieved documents, so they are a sensitive data store:

- Redact PII at write time, not at read time.
- Set retention per log class. Keep audit metadata longer than raw prompt text.
- Restrict read access to the audit role, and log reads of the audit logs themselves.

### Use semantic telemetry and trace replay

A status code will not explain why an agent chose the wrong tool. Record top-k chunk IDs, similarity scores, and tool-selection rationale if your framework exposes it. Then replay the trace in staging with frozen retrieval results to determine whether the failure came from retrieval, the prompt, or the model. Replay depends on the ACL versions and chunk snapshots captured above.

### Further reading

- For governance framing of autonomous agents, see [CSA's agentic governance research](https://labs.cloudsecurityalliance.org/research/governance-nist-ai-agent-standards-agentic-governance-v1-csa).
- For the risk categories these traces help detect, see the [OWASP Top 10 for LLM Applications 2025](https://owasp.github.io/www-project-top-10-for-large-language-model-applications/assets/PDF/OWASP-Top-10-for-LLMs-v2025.pdf).

## Performance and cost: keeping guardrails from becoming the bottleneck

Guardrails are cheap to add and expensive to discover late. Measure their overhead before you tune them.

**Measure the baseline first.** Record p50 and p95 latency for retrieval, generation, and each tool call separately, using production-like traffic. Without a pre-guardrail baseline, you cannot tell whether a 300 ms regression came from the policy check, the vector store, or a slow downstream API. Tag each span so the breakdown is per step.

**Compare filter placement by cost, not just correctness.** Pre-retrieval ACL filtering narrows the search space before ranking. It protects recall within the allowed set and never spends tokens on documents the user cannot see. Post-retrieval filtering is easier to bolt on, but it fetches top-k, discards many results, and often leaves too few usable chunks. Measure recall@k on authorized queries and the share of retrieved tokens dropped before generation. That share is your wasted spend.

**Batch or cache policy decisions.** Entitlements usually change over minutes, not milliseconds. Resolve a user's permissions once per request, or cache them with a short TTL, and evaluate document rules locally against that set. Calling an external policy engine per chunk turns one query into dozens of network round trips and makes that engine's availability your availability.

**Bound the loop.** Cap agent steps, tool calls per request, and per-tool quotas. When a limit is hit, return a partial result with an explicit reason instead of retrying. This caps worst-case cost and limits blast radius when an agent loops or is steered by injected content.

**Track cost per successful task.** Cost per token hides the expensive parts: retries, denied tool calls, and abandoned runs. Divide total spend (model, tools, guardrail compute) by the number of tasks that completed correctly. A cheap model that fails verification half the time often costs more than a stronger one that succeeds on the first attempt.

**Spend where the risk is.** Reserve the strongest checks, such as human approval and secondary model review, for writes, payments, external messages, and sensitive data access. Use cheap local checks (schema validation, allowlists, secret-pattern matching) everywhere else. Guardrails become a bottleneck when they are uniform. They stay affordable when their cost tracks risk.

## Regulatory and standards landscape: what to map to now

Map your deployment to a security taxonomy first, then to governance obligations. Waiting for legal guidance before building a control inventory usually means the inventory never gets built.

**Security baseline: NIST AI 100-2 E2025.** Use the NIST adversarial machine learning taxonomy as the shared vocabulary for assessing agentic systems, especially tool calling and retrieval. The provided sources do not include the report's text, so verify category names and scope against NIST before citing them. For agent-specific framing, see the [Cloud Security Alliance review of NIST agent standards](https://labs.cloudsecurityalliance.org/research/governance-nist-ai-agent-standards-agentic-governance-v1-csa).

**Voluntary versus binding rules.** Most agentic controls today sit in voluntary frameworks or sector expectations. Japan's soft-law approach and sector-specific expectations for finance or healthcare: Not found in provided sources. Treat voluntary frameworks as the audit floor, and track binding rules separately by jurisdiction and sector.

**Control matrix.** Map every threat in your threat model to one control, one owner, and one evidence artifact. The [OWASP Top 10 for LLM Applications 2025](https://owasp.github.io/www-project-top-10-for-large-language-model-applications/assets/PDF/OWASP-Top-10-for-LLMs-v2025.pdf) is a usable starting list of threat categories. For agentic threats, see the [URANIWAI analysis](https://www.uraniwai.com/en/article/threads-of-agentic-ai-reported-as-owasp-llm-top10). A standalone OWASP Top 10 for Agentic Applications (2026) document: Not found in provided sources.

| Threat | Control | Owner | Evidence artifact |
|---|---|---|---|
| Prompt injection via retrieved content | Input/output guardrails, tool allowlist | AppSec | Red-team report, guardrail eval logs |
| Excessive agent permissions | Least-privilege tool scopes | Platform eng | IAM policy diffs, scope review record |
| Unauthorized retrieval | ACL-filtered retrieval at query time | Data platform | Access test results, index ACL config |
| Unbounded high-impact actions | Human approval gate | Product owner | Approval logs |

**Time-sensitive claims.** Re-verify these before publication or audit:

- Regulatory status by jurisdiction and sector
- Standard editions and version labels (for example, "E2025" and "2026" references)
- Vendor guardrail capabilities and product claims
- Any survey statistics, which must be attributed to their source and not presented as universal

Most sources in this evidence set have unknown dates, so treat them as unverified until checked against the primary document.

## Rollout playbook: staged promotion from pilot to production

Most production failures in agent and RAG systems are rollout failures, not model failures. Write access is granted too early, nobody defines "good enough," and nobody tests the way back. A staged plan fixes this by making each promotion a decision backed by evidence.

**Scope high-risk agents first, and start read-only.** Rank agents by blast radius. Anything that writes to systems of record, sends external messages, or touches regulated data goes to the front of the review queue. Launch these in read-only or shadow mode, where the agent proposes actions and logs what it would have done. Enable writes only after shadow decisions match human decisions on your eval set.

**Define exit criteria per stage.** Set thresholds before the pilot starts, not after you see the numbers:

- **Groundedness and citation accuracy** on a fixed, versioned eval set, with a floor for each stage.
- **Zero ACL violations** in red-team tests. This is a hard gate, not a percentage. One leaked chunk fails the stage.
- **Alert response times**, measured from alert firing to human acknowledgment and to mitigation, on the on-call path you will actually use.

Version the eval set alongside prompts and index snapshots so scores are reproducible.

**Put prompt-injection red-teaming in CI.** Treat injection as a regression category, not a periodic exercise. Run PyRIT or a comparable harness on every change to prompts, tool definitions, or retrieval config. Use a corpus of poisoned documents: instructions hidden in retrieved text, injected tool outputs, and exfiltration attempts through links or rendered markdown images. Fail the build if any tool call that policy should block gets through. Add every real incident to the corpus.

*Edge case:* an agent passes your corpus but fails on an input type you never tested, such as PDF comments or image alt text. The corpus is a living asset and needs ongoing maintenance.

**Specify rollback before launch.** Test each mechanism in staging:

- **Per-tool feature flags**, so disabling one write tool does not require a redeploy.
- **A kill switch for the agent loop** that stops new runs and moves in-flight runs to a safe terminal state.
- **Index versioning.** Each ingest writes to a new version, and an alias points to the active one. Reverting a bad ingest means repointing the alias, not re-embedding under pressure.

*Observability tip:* stamp every trace with flag state, model configuration, and index version. Without these, incident timelines cannot be reconstructed.

**Assign named owners.** Name one person for each role:

- **Policy:** what the agent may do and which data it may touch.
- **Approvals:** who signs off each stage promotion.
- **Incident response:** who can pull the kill switch at 3 a.m.

Shared ownership usually means nobody owns the kill switch.

**Further reading on governance context:** [CSA agentic AI governance research](https://labs.cloudsecurityalliance.org/research/governance-nist-ai-agent-standards-agentic-governance-v1-csa), [OWASP Top 10 for LLM Applications 2025](https://owasp.github.io/www-project-top-10-for-large-language-model-applications/assets/PDF/OWASP-Top-10-for-LLMs-v2025.pdf). This section's specific recommendations are engineering judgment, not claims drawn from these sources.


> **[IMAGE GENERATION FAILED]** Figure 3: Staged promotion path. Each stage advances only when its governance gate criteria are met.
>
> **Alt:** Diagram of staged promotion stages from pilot to production with gate criteria between stages
>
> **Prompt:** Clean horizontal staged flow diagram, white background: Stage 0 Pilot (read-only, single user) -> Stage 1 Internal beta (ACL filters verified, logging on) -> Stage 2 Limited production (write actions behind approval, kill switch tested) -> Stage 3 General availability (drift monitoring, periodic access review). Diamond gate markers between stages labeled with criteria. Minimal style, sans-serif labels.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 14h1m19.621991126s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '50479s'}]}}

