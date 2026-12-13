"""AgentWriter AI - FastAPI frontend for the LangGraph workflow.

`backend.app` is the compiled LangGraph workflow. /api/run is protected by an optional API key and a rate limit
(api_guard.py); /metrics exposes Prometheus metrics.

Run:   python app.py            (or: uvicorn app:app --reload)
Open:  http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Generator

import uvicorn
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

# ------------------------------------------------------------
# Import the compiled LangGraph workflow (importing no longer runs a demo generation).
# ------------------------------------------------------------
import api_guard
from backend import app as workflow

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
IMAGES_DIR = BASE_DIR / "images"
OUTPUTS_DIR = BASE_DIR / "outputs"

TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# Logging
# -------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("langgraph-fastapi")

# --------------------------------------------
# FastAPI application
# --------------------------------------------
app = FastAPI(
    title="LangGraph Blog Agent",
    description="FastAPI frontend for the existing LangGraph workflow.",
    version="1.0.0",
)

LIMITER = api_guard.configured_limiter()
RUNS = Counter("blog_runs_total", "Workflow run requests by outcome", ["outcome"])

# -------------------------------------------------------
# Static files
# -------------------------------------------------------
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# backend.py saves generated images inside images/
app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

# ------------------------------------------------
# Templates
# ------------------------------------------------
templates = Jinja2Templates(directory=TEMPLATES_DIR)


# -------------------------------------------------
# Request schema
# -------------------------------------------------
class AgentRunRequest(BaseModel):
    topic: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The technical blog topic.",
    )


# --------------------------------------------
# Serialization helpers
# --------------------------------------------
def make_serializable(value: Any) -> Any:
    """
    Recursively convert Pydantic models and other values
    into JSON-compatible Python values.
    """
    if hasattr(value, "model_dump"):
        return make_serializable(value.model_dump())

    if hasattr(value, "dict"):
        return make_serializable(value.dict())

    if isinstance(value, dict):
        return {str(key): make_serializable(item) for key, item in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [make_serializable(item) for item in value]

    return value


def create_sse_event(
    payload: dict[str, Any],
    event_name: str | None = None,
) -> str:
    """Convert a dictionary to a Server-Sent Event message."""
    encoded_payload = json.dumps(jsonable_encoder(payload), ensure_ascii=False)

    lines: list[str] = []

    if event_name:
        lines.append(f"event: {event_name}")

    lines.append(f"data: {encoded_payload}")

    return "\n".join(lines) + "\n\n"


def normalize_stream_chunk(
    chunk: Any,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """
    Normalize LangGraph streaming chunks.

    With subgraphs=True, LangGraph returns (namespace, update), e.g.
        (("reducer:<task-id>",), {"merge_content": {...}})
    Root graph updates may also be plain dictionaries depending on version.
    """
    if isinstance(chunk, tuple) and len(chunk) == 2 and isinstance(chunk[1], dict):
        raw_namespace = chunk[0] or ()
        namespace = tuple(str(item) for item in raw_namespace)
        return namespace, chunk[1]

    if isinstance(chunk, dict):
        return (), chunk

    return (), {}


def get_plan_task_map(plan: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Create a task lookup using each task ID."""
    task_map: dict[int, dict[str, Any]] = {}

    tasks = plan.get("tasks", []) if isinstance(plan, dict) else []

    if not isinstance(tasks, list):
        return task_map

    for task in tasks:
        if not isinstance(task, dict):
            continue

        try:
            task_id = int(task["id"])
        except (KeyError, TypeError, ValueError):
            continue

        task_map[task_id] = task

    return task_map


def save_final_markdown(run_id: str, markdown: str) -> Path:
    """
    Save a predictable copy of the generated Markdown.

    backend.py can continue saving its original title-based file.
    """
    run_directory = OUTPUTS_DIR / run_id
    run_directory.mkdir(parents=True, exist_ok=True)

    output_file = run_directory / "blog.md"
    output_file.write_text(markdown, encoding="utf-8")

    return output_file


def stage_event(stage_id: str, label: str, status: str, detail: str | None = None) -> str:
    payload: dict[str, Any] = {
        "type": "stage",
        "id": stage_id,
        "label": label,
        "status": status,
    }
    if detail:
        payload["detail"] = detail
    return create_sse_event(payload)


# ------------------------------------------------
# LangGraph streaming
# ------------------------------------------------
def stream_workflow(
    topic: str,
    run_id: str,
) -> Generator[str, None, None]:
    """
    Run the existing LangGraph workflow and stream observable
    execution updates to the browser.

    Exposes node status, the routing decision, research queries and
    source count, the structured article plan, completed actions,
    image-processing status and the final Markdown.
    It does not expose private model reasoning.
    """
    config = {
        "configurable": {"thread_id": run_id},
        "max_concurrency": 4,
    }

    workflow_input = {
        "topic": topic,
        "sections": [],
    }

    task_map: dict[int, dict[str, Any]] = {}
    completed_task_ids: set[int] = set()

    final_markdown = ""
    workers_completed_event_sent = False
    reducer_started_event_sent = False

    try:
        yield create_sse_event({"type": "run_started", "run_id": run_id, "topic": topic})
        yield stage_event(
            "router",
            "Analyze the request",
            "running",
            "Determining whether the topic requires current web research.",
        )

        stream = workflow.stream(
            workflow_input,
            config=config,
            stream_mode="updates",
            subgraphs=True,
        )

        for raw_chunk in stream:
            namespace, updates = normalize_stream_chunk(raw_chunk)

            if not updates:
                continue

            for node_name, raw_node_update in updates.items():
                node_update = make_serializable(raw_node_update)

                if not isinstance(node_update, dict):
                    node_update = {}

                # =================================================
                # Router
                # =================================================
                if node_name == "router":
                    mode = str(node_update.get("mode", "closed_book"))
                    needs_research = bool(node_update.get("needs_research", False))
                    queries = node_update.get("queries", [])

                    yield create_sse_event(
                        {
                            "type": "routing",
                            "mode": mode,
                            "needs_research": needs_research,
                            "queries": queries,
                        }
                    )
                    yield stage_event(
                        "router",
                        "Analyze the request",
                        "completed",
                        f"Selected {mode.replace('_', ' ')} mode.",
                    )

                    if needs_research:
                        yield stage_event(
                            "research",
                            "Research authoritative sources",
                            "running",
                            "Searching the web and preparing a deduplicated evidence pack.",
                        )
                    else:
                        yield stage_event(
                            "orchestrator",
                            "Create the article plan",
                            "running",
                            "Creating the article structure, goals and writing tasks.",
                        )

                # =================================================
                # Research
                # =================================================
                elif node_name == "research":
                    evidence = node_update.get("evidence", [])

                    if not isinstance(evidence, list):
                        evidence = []

                    yield create_sse_event(
                        {
                            "type": "research_complete",
                            "count": len(evidence),
                            "evidence": evidence[:12],
                        }
                    )
                    yield stage_event(
                        "research",
                        "Research authoritative sources",
                        "completed",
                        f"Prepared {len(evidence)} deduplicated sources.",
                    )
                    yield stage_event(
                        "orchestrator",
                        "Create the article plan",
                        "running",
                        "Creating sections, goals, bullets and target word counts.",
                    )

                # =================================================
                # Orchestrator
                # =================================================
                elif node_name == "orchestrator":
                    plan = node_update.get("plan", {})

                    if not isinstance(plan, dict):
                        plan = {}

                    task_map = get_plan_task_map(plan)

                    yield create_sse_event({"type": "plan", "plan": plan})
                    yield stage_event(
                        "orchestrator",
                        "Create the article plan",
                        "completed",
                        f"Created {len(task_map)} article sections.",
                    )
                    yield stage_event(
                        "workers",
                        "Write the planned sections",
                        "running",
                        "Section workers are writing the article in parallel.",
                    )

                # =================================================
                # Workers
                # =================================================
                elif node_name == "worker":
                    sections = node_update.get("sections", [])

                    if not isinstance(sections, list):
                        sections = []

                    for section in sections:
                        if not isinstance(section, (list, tuple)):
                            continue

                        if len(section) != 2:
                            continue

                        raw_task_id, section_markdown = section

                        try:
                            task_id = int(raw_task_id)
                        except (TypeError, ValueError):
                            continue

                        # A parallel worker update should be sent once.
                        if task_id in completed_task_ids:
                            continue

                        completed_task_ids.add(task_id)

                        task_information = task_map.get(task_id, {})
                        title = task_information.get("title", f"Section {task_id}")

                        yield create_sse_event(
                            {
                                "type": "section_complete",
                                "task_id": task_id,
                                "title": title,
                                "markdown": str(section_markdown),
                                "completed": len(completed_task_ids),
                                "total": len(task_map),
                            }
                        )

                    if (
                        task_map
                        and len(completed_task_ids) >= len(task_map)
                        and not workers_completed_event_sent
                    ):
                        workers_completed_event_sent = True

                        yield stage_event(
                            "workers",
                            "Write the planned sections",
                            "completed",
                            f"Completed all {len(task_map)} sections.",
                        )
                        yield stage_event(
                            "reducer",
                            "Assemble the final article",
                            "running",
                            "Merging the sections and planning useful visuals.",
                        )

                        reducer_started_event_sent = True

                # =================================================
                # Reducer subgraph: merge
                # =================================================
                elif node_name == "merge_content":
                    if not reducer_started_event_sent:
                        yield stage_event(
                            "reducer",
                            "Assemble the final article",
                            "running",
                            "Merging the sections and planning useful visuals.",
                        )
                        reducer_started_event_sent = True

                    yield create_sse_event(
                        {
                            "type": "substage",
                            "id": "merge_content",
                            "label": "Merged the sections",
                            "status": "completed",
                            "namespace": list(namespace),
                        }
                    )

                # =================================================
                # Reducer subgraph: decide images
                # =================================================
                elif node_name == "decide_images":
                    image_specs = node_update.get("image_specs", [])
                    image_count = len(image_specs) if isinstance(image_specs, list) else 0

                    yield create_sse_event(
                        {
                            "type": "substage",
                            "id": "decide_images",
                            "label": "Planned the visuals",
                            "status": "completed",
                            "detail": f"{image_count} image(s) planned.",
                            "namespace": list(namespace),
                        }
                    )

                # =================================================
                # Reducer subgraph: image generation and final text
                # =================================================
                elif node_name == "generate_and_place_images":
                    generated_final = node_update.get("final")

                    if generated_final:
                        final_markdown = str(generated_final)

                    yield create_sse_event(
                        {
                            "type": "substage",
                            "id": "generate_images",
                            "label": "Generated and placed visuals",
                            "status": "completed",
                            "namespace": list(namespace),
                        }
                    )

                # =================================================
                # Root reducer update
                # =================================================
                elif node_name == "reducer":
                    generated_final = node_update.get("final")

                    if generated_final:
                        final_markdown = str(generated_final)

        # -----------------------------------------------------
        # Determine the final markdown when the root returned
        # -----------------------------------------------------
        if not final_markdown:
            snapshot = workflow.get_state(config).values
            final_markdown = str(snapshot.get("final", "") or "")

        if not final_markdown:
            raise RuntimeError("The workflow finished but produced no article.")

        save_final_markdown(run_id, final_markdown)

        yield stage_event(
            "reducer",
            "Assemble the final article",
            "completed",
            "The article and visuals are ready.",
        )
        yield create_sse_event(
            {
                "type": "complete",
                "run_id": run_id,
                "markdown": final_markdown,
                "download_url": f"/api/runs/{run_id}/download",
            }
        )

    except GeneratorExit:
        logger.info("Browser disconnected from run %s", run_id)
        raise

    except Exception as error:
        logger.exception("Workflow run %s failed", run_id)

        yield create_sse_event(
            {
                "type": "error",
                "run_id": run_id,
                "message": str(error),
            }
        )


# ---------------------------------------------------------------------------
# Page endpoint
# ---------------------------------------------------------------------------
@app.get(
    "/",
    response_class=HTMLResponse,
)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "page_title": "LangGraph Agent Writer",
        },
    )


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------
@app.get("/metrics")
def prometheus_metrics():
    """Prometheus scrape endpoint. Keep it off the public internet (the AWS Terraform blocks it at the load balancer)."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "workflow": "loaded",
    }


# ---------------------------------------------------------------------------
# Agent execution endpoint
# ---------------------------------------------------------------------------
@app.post("/api/run")
def run_agent(
    request_data: AgentRunRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
):
    # /api/run starts many billable LLM calls: require the key when BLOG_API_KEY is set, and rate-limit per client.
    if not api_guard.key_ok(x_api_key, os.getenv("BLOG_API_KEY")):
        RUNS.labels("unauthorized").inc()
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key.")
    client = request.client.host if request.client else "unknown"
    if not LIMITER.allow(client):
        RUNS.labels("rate_limited").inc()
        raise HTTPException(status_code=429, detail="Too many runs; try again in a minute.")
    RUNS.labels("started").inc()

    topic = request_data.topic.strip()

    if len(topic) < 3:
        raise HTTPException(
            status_code=422,
            detail="Please provide a valid topic.",
        )

    run_id = uuid.uuid4().hex

    return StreamingResponse(
        stream_workflow(
            topic=topic,
            run_id=run_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Markdown download endpoint
# ---------------------------------------------------------------------------
@app.get("/api/runs/{run_id}/download")
def download_markdown(run_id: str):
    # Only allow safe run ID characters.
    safe_run_id = "".join(
        character
        for character in run_id
        if character.isalnum()
        or character in {"-", "_"}
    )

    if safe_run_id != run_id:
        raise HTTPException(
            status_code=400,
            detail="Invalid run ID.",
        )

    output_file = (
        OUTPUTS_DIR
        / safe_run_id
        / "blog.md"
    )

    if not output_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Generated Markdown file was not found.",
        )

    return FileResponse(
        path=output_file,
        media_type="text/markdown",
        filename=f"generated-blog-{safe_run_id[:8]}.md",
    )


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
