"""HTTP-level tests for the API guard and metrics (no LLM calls: the workflow is replaced by a stub)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CHECKPOINTER", "memory")
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy")
pytest.importorskip("langgraph.checkpoint.postgres")
pytest.importorskip("langchain_ollama")
pytest.importorskip("langchain_groq")
pytest.importorskip("google.genai")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

import api_guard
import app as app_module


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "stream_workflow", lambda topic, run_id: iter(["data: {}\n\n"]))
    monkeypatch.setattr(app_module, "LIMITER", api_guard.RateLimiter(2))
    return TestClient(app_module.app)


def test_health_and_metrics(client):
    assert client.get("/api/health").json()["status"] == "ok"
    r = client.get("/metrics")
    assert r.status_code == 200 and "blog_runs_total" in r.text


def test_run_requires_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("BLOG_API_KEY", "s3cret")
    assert client.post("/api/run", json={"topic": "self attention"}).status_code == 401
    assert client.post("/api/run", json={"topic": "self attention"}, headers={"X-API-Key": "bad"}).status_code == 401
    assert client.post("/api/run", json={"topic": "self attention"}, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_run_is_rate_limited(client, monkeypatch):
    monkeypatch.delenv("BLOG_API_KEY", raising=False)
    codes = [client.post("/api/run", json={"topic": "self attention"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_download_rejects_path_tricks(client):
    assert client.get("/api/runs/..%2f..%2fetc%2fpasswd/download").status_code in (400, 404)
    assert client.get("/api/runs/does-not-exist/download").status_code == 404
