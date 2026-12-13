from __future__ import annotations

import operator
from datetime import date
from typing import TypedDict, List, Annotated, Literal, Optional

from langchain_tavily import TavilySearch
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, field_validator
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from pathlib import Path
import logging
import time, uuid, re, json, os, psycopg
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from psycopg.rows import dict_row
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv

import governance

load_dotenv()

log = logging.getLogger("agent_blog")

def _parse_json_list(v):
    """Accept a real list or a JSON string that contains a list."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v

def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)

def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "Database_URL is missing. Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url

class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3-6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(
        ...,
        description="Target word count for this section (120-550).",
    )
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

    @field_validator("bullets", "tags", mode="before")
    @classmethod
    def _parse_lists(cls, v):
        return _parse_json_list(v)

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal[
        "explainer", "tutorial", "news_roundup", "comparison", "system_design"
    ] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

    @field_validator("tasks", "constraints", mode="before")
    @classmethod
    def _parse_lists(cls, v):
        return _parse_json_list(v)

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)

    @field_validator("queries", mode="before")
    @classmethod
    def _parse_lists(cls, v):
        return _parse_json_list(v)

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # keep if Tavily provides; do not rely on it
    snippet: Optional[str] = None
    source: Optional[str] = None

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)

class ImageSpec(BaseModel):
    after_heading: str = Field(...,
                                   description="Exact '## ...' heading text of the section the image goes right after.")
    filename: str = Field(..., description="e.g. self_attention_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")

# size: Literal["1024X1024", "1024X1536", "1536X1024"] = "1024X1024"
# quality: Literal["low", "medium", "high"] = "medium"

class GlobalImagePlan(BaseModel):
    # md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)

    @field_validator("images", mode="before")
    @classmethod
    def _parse_images(cls, v):
        return _parse_json_list(v)

class State(TypedDict):
    topic: str

    #routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # workers / reducer
    # each worker returns [(task_id, markdown)]; results are concatenated
    sections: Annotated[List[tuple[int, str]], operator.add]

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str

llm = ChatAnthropic(
    model="claude-haiku-5-5",
    max_tokens=8192,
)

#llm = ChatGroq(
   # model="openai/gpt-oss-120b",
   # api_key=GROQ_API_KEY,
   # max_retries=8,
   # timeout=120,
#)
#llm = ChatOllama(
#    model="llama3.1:8b",
#    base_url="http://localhost:11434",
#    temperature=0,
#    num_ctx=32768,
#    num_ctx=8192,
#)
# ------------------------------
# 3) Router (decide upfront)
# ------------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing policy/regulation.

- If needs research=true:
- Output 3-10 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- If user asked for "last week/this week/latest", reflect that constraint IN THE QUERIES.
"""

def router_node(state: State) -> dict:

    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}"),
        ]
    )

    # Derive the boolean from the mode so the two fields can never disagree
    mode = decision.mode
    needs_research = mode != "closed_book"

    # If research is needed but the model returned no queries, search the topic itself
    queries = decision.queries or ([topic] if needs_research else [])

    return  {
        "needs_research": needs_research,
        "mode": mode,
        "queries": queries,
    }

def route_next(state: State) -> str:
      return "research" if state["needs_research"] else "orchestrator"

# ---------------------------------
# 4) Research (Tavily)
# ---------------------------------
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:

    tool = TavilySearch(max_results=max_results)
    #results = tool.invoke({"query": query})
    results = tool.invoke({"query": query}).get("results", [])

    normalized: List[dict] = []
    for r in results or []:
        normalized.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": r.get("content") or r.get("snippet") or "",
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            }
        )
    return normalized

RESEARCH_SYSTEM = """You are a research sysnthesizer for technical writing.

Given raw web search results, produce a deduplicated list of Evidence Item objects.


Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
  If missing or unclear, set published_at=null. Do NOY guess
- Keep snippets short.
- Deduplicate by URL.
"""

_KB = None


def _kb_evidence(queries: List[str]) -> List[dict]:
    """Optional governed internal knowledge (BLOG_KB_DIR). Tenant and groups come from BLOG_TENANT / BLOG_KB_GROUPS:
    this app has no user login, so identity is deployment configuration (see governed_rag/ and the wiki)."""
    global _KB
    kb_dir = os.getenv("BLOG_KB_DIR")
    if not kb_dir:
        return []
    from governed_rag import load_kb_dir
    tenant = os.getenv("BLOG_TENANT", "default")
    groups = {g.strip() for g in os.getenv("BLOG_KB_GROUPS", "all").split(",") if g.strip()}
    if _KB is None:
        _KB = load_kb_dir(kb_dir, tenant, groups)
    out, seen = [], set()
    for q in queries:
        for h in _KB.search(q, tenant, groups, k=3):
            if h.chunk.doc_id not in seen:
                seen.add(h.chunk.doc_id)
                out.append({"title": h.chunk.title, "url": f"kb://{tenant}/{h.chunk.doc_id}",
                            "snippet": h.chunk.text[:300], "published_at": None, "source": "internal"})
    return out


def research_node(state: State) -> dict:

    # take the first 10 queries from state
    queries = (state.get("queries", []) or [])[:6]
    #max_results = 6

    raw_results: List[dict] = []

    for q in queries:
        try:
            raw_results.extend(_tavily_search(q, max_results=5))
        except Exception as e:
            log.warning("Search failed for %r: %s", q, e)

    # Web content is untrusted: drop bad URLs, blocked hosts and instruction-like text BEFORE it reaches any prompt
    raw_results, stats = governance.screen_results(raw_results)
    if stats["seen"] - stats["kept"]:
        log.warning("evidence screening: %s", stats)

    # Deduplicate by URL and keep only items that have one
    evidence: dict[str, EvidenceItem] = {}
    for r in raw_results + _kb_evidence(queries):
        url = (r.get("url") or "").strip()
        if not url or url in evidence:
            continue
        evidence[url] = EvidenceItem(
            title=r.get("title") or url,
            url=url,
            published_at=r.get("published_at"),
            snippet=(r.get("snippet") or "")[:300],
            source=r.get("source"),
        )

    return {"evidence": list(evidence.values())}

# --------------------------------
# 5) Orchestrator (Plan)
# --------------------------------
ORCH_SYSTEM =     """You are a senior technical writer and developer advocate
Your job is to produce a highly actionable outline for technical blog post

Hard requirements:
- Create 5-9 sections (tasks) suitable for the topic and audience
- Each task must include:
  1) goal (1 sentence)
  2) 3-6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120-550)

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book:
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient sources" and includes only what can be supported.


Output must strictly match the Plan schema.
"""

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)

    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    plan = planner.invoke(
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n\n"
                    f"Evidence (ONLY use for fresh claims; may be empty):\n"
                    f"{governance.evidence_block([e.model_dump() for e in evidence], limit=16)}"
                )
            ),
        ]
    )

    return {"plan": plan}

# --------------------------------
# Fan out
# --------------------------------
def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]

# ----------------------------------
# 7) Worker (write one section)
# ----------------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (+-15).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == "news_roundup" do NOT turn this into a tutorial/how to guide.
  Do NOT teach web scrapping, RSS, automation, or "how to fetch news" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

def worker_node(payload: dict) -> dict:

    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    topic = payload["topic"]
    mode = payload.get("mode", "closed_book")

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    evidence_text = governance.evidence_block([e.model_dump() for e in evidence], limit=20) if evidence else ""

    section_md = extract_text(llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog_kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets: {bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )
            ),
        ]
    ).content).strip()

    # Enforce the grounding policy in code: when citations are required (or the blog is open_book), any link that is
    # not in the evidence set is removed rather than trusting the model to obey "only use Evidence URLs".
    if mode == "open_book" or task.requires_citations or task.requires_research:
        section_md, removed = governance.enforce_citations(section_md, [e.url for e in evidence])
        if removed:
            log.warning("section %s: removed %d link(s) not in evidence", task.id, len(removed))

    return {"sections": [(task.id, section_md)]}

# ==============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
#  =============================================================
def merge_content(state: State) -> dict:

    plan = state["plan"]

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}

DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Decide if images/diagrams are needed for THIS blog.

Rules:
- Max 3 images total; each must materially improve understanding (diagram/flow).
- For each give after_heading: the EXACT '## Section Title' line (copy it verbatim)
  of the section the image should appear after.
- Do NOT rewrite or return the blog text.
- If no images needed: return images=[].
"""

def decide_images(state: State) -> dict:

    planner = llm.with_structured_output(GlobalImagePlan)
    plan = state["plan"]
    merged_md = state["merged_md"]

    # Send only headings + a short preview of each section, not the full text
    outline = "\n".join(
        line for line in merged_md.splitlines() if line.startswith('## ')
    )

    image_plan = planner.invoke(
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=f"Blog title: {plan.blog_title}\nTopic: {state['topic']}\n\n"
                        f"Section headings:\n{outline}\n\n"
                        f"Blog (for context):\n{merged_md[:12000]}"
                ),
        ]
    )

    lines = merged_md.split("\n")
    specs = []
    for i, img in enumerate(image_plan.images[:3], start=1):
        placeholder = f"[[IMAGE_{i}]]"
        target = img.after_heading.strip()
        # find the heading, then the end of that section (next '##' of EDF)
        start = next((n for n, l in enumerate(lines) if l.strip() == target), None)
        if start is None:
            insert_at = len(lines)               # heading not matched: put at end
        else:
            insert_at = next(
                (n for n in range(start + 1, len(lines)) if lines[n].startswith("## ")),
                len(lines),
            )
        lines[insert_at:insert_at] = ["", placeholder, ""]
        spec = img.model_dump()
        spec["placeholder"] = placeholder
        specs.append(spec)

    return {"md_with_placeholders": "\n".join(lines), "image_specs": specs}

def _gemini_generate_image_bytes(prompt: str) -> bytes:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set")

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_ONLY_HIGH",
                )
            ],
        ),
    )

    parts = getattr(resp, "parts", None)
    if not parts and getattr(resp, "candidates", None):
        try:
            parts = resp.candidates[0].content.parts
        except Exception:
            parts = None
    if not parts:
        raise RuntimeError("No image returned (safety/quota/SDK change).")

    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data
    raise RuntimeError("No inline image bytes found in response.")


def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []
    out_file = Path(f"{re.sub(r'[^a-z0-9_]+', '', plan.blog_title.lower().replace(' ', '_')) or 'blog'}.md")

    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    for spec in image_specs:
        placeholder = spec["placeholder"]
        filename = spec["filename"]
        out_path = images_dir / filename

        if not out_path.exists():
            try:
                out_path.write_bytes(_gemini_generate_image_bytes(spec["prompt"]))
            except Exception as e:
                md = md.replace(
                    placeholder,
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption', '')}\n>\n"
                    f"> **Alt:** {spec.get('alt', '')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt', '')}\n>\n"
                    f"> **Error:** {e}\n",
                )
                continue

        md = md.replace(
            placeholder, f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        )

    out_file.write_text(md, encoding="utf-8")
    return {"final": md}

# -------------------------------
# 9) Build reducer subgraph
# -------------------------------
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

reducer_subgraph

# -------------------------------
# 9) Build graph
# -------------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

# =====================================
# PostgreSQL Checkpointer
# =====================================
# CHECKPOINTER=memory is for tests and CI only (state is lost on restart); production uses PostgreSQL.
if os.getenv("CHECKPOINTER", "postgres").lower() == "memory":
    from langgraph.checkpoint.memory import InMemorySaver
    checkpointer = InMemorySaver()
else:
    DATABASE_URL = get_database_url()

    _conn = psycopg.connect(
        DATABASE_URL,
        autocommit=True,
        row_factory=dict_row
    )

    checkpointer = PostgresSaver(_conn)
    checkpointer.setup()

app = g.compile(checkpointer=checkpointer)

app

# --------------------------------------
# 10) Runner
# --------------------------------------
#def run(topic: str):

# NOTE: this demo run used to execute at import time, so importing backend (for example uvicorn app:app) started a
# full, billable blog generation on every server start. It now runs only via `python backend.py`.
if __name__ == "__main__":
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "max_concurrency": 4,
    }
    as_of: Optional[str] = None

    if as_of is None:
        as_of = date.today().isoformat()

    init = {
        "topic": "Self Attention in Transformer Architecture",
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of,
        "recent_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }

    t0 = time.time()

    # Stream progress: one line per finished node
    for step in app.stream(init, config=config, stream_mode="updates"):
        elapsed = time.time() - t0
        for node_name in step:
            print(f"{elapsed:6.1f}s  finished: {node_name}")

    print(f"\nDone in {time.time() - t0:.1f}s")

    # Read the real, merged state from the checkpoint (not just the last update)
    state = app.get_state(config).values

    plan = state.get("plan")
    print("Blog title:", plan.blog_title if plan else "n/a")
    print("Mode:", state.get("mode"))
    print("Evidence items:", len(state.get("evidence", [])))
    print("Sections written:", len(state.get("sections", [])))
    print("Final length (chars):", len(state.get("final", "")))

    # Where the file was saved
    import glob, os
    print("\nSaved in:", os.getcwd())
    print("Markdown files:", glob.glob("*.md"))