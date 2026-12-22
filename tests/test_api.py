from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.config import Settings
from rag.factory import Components
from rag.service import RAGService

pytestmark = pytest.mark.unit


@pytest.fixture
def client(settings: Settings, components: Components, service: RAGService):  # type: ignore[no-untyped-def]
    app = create_app(settings, components=components, service=service)
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["points"] > 0 and body["llm_provider"] == "fake"


def test_index_page(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "Handbook Q&amp;A" in r.text


def test_query(client: TestClient) -> None:
    r = client.post("/query", json={"question": "What is the Brex User Limit per month?"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert body["citations"][0]["doc_id"] == "people/spending.md"
    assert body["verification"]["citation_precision"] == 1.0
    assert body["sources"][0]["rank"] == 1


def test_query_validation(client: TestClient) -> None:
    assert client.post("/query", json={"question": "x"}).status_code == 422
    assert client.post("/query", json={"question": "valid?", "mode": "magic"}).status_code == 422


def test_search_with_section_filter(client: TestClient) -> None:
    r = client.post("/search", json={"query": "incident", "sections": ["engineering"], "top_k": 3})
    assert r.status_code == 200
    assert all(s["doc_id"].startswith("engineering/") for s in r.json())


def test_stream(client: TestClient) -> None:
    with client.stream("POST", "/query/stream", json={"question": "What is the Brex limit?"}) as r:
        text = "".join(r.iter_text())
    events = [
        line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("event:")
    ]
    assert events[0] == "sources" and events[-1] == "final" and "token" in events
    final = [ln for ln in text.splitlines() if ln.startswith("data:")][-1]
    assert json.loads(final[5:])["refused"] is False


def test_api_key_enforced(settings: Settings, components: Components, service: RAGService) -> None:
    secured = settings.model_copy(update={"api_key": "s3cret"})
    with TestClient(create_app(secured, components=components, service=service)) as c:
        assert c.post("/query", json={"question": "Brex limit?"}).status_code == 401
        ok = c.post("/query", json={"question": "Brex limit?"}, headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 200
