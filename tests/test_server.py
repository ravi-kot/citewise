import pytest
from fastapi.testclient import TestClient

from citewise.server.app import create_app
from citewise.server.service import Service


@pytest.fixture
def client(indexed):
    ws, llm = indexed
    return TestClient(create_app(Service(ws, llm=llm)))


def test_page_info_and_health(client):
    assert client.get("/api/health").json()["status"] == "ok"
    info = client.get("/api/info").json()
    assert info["name"] == "Test assistant" and {c["letter"] for c in info["collections"]} >= {"S", "V"}
    assert "<html" in client.get("/").text.lower()


def test_chat_round_trip_with_sources(client):
    chat = client.post("/api/chats", json={}).json()
    reply = client.post(
        f"/api/chats/{chat['id']}/messages", json={"text": "How many hours should adults sleep per night?"}
    ).json()
    assistant = reply["messages"][-1]
    assert assistant["role"] == "assistant" and assistant["sources"]
    loaded = client.get(f"/api/chats/{chat['id']}").json()
    assert len(loaded["messages"]) == 2


def test_knowledge_update_needs_confirmation(client):
    chat = client.post("/api/chats", json={}).json()
    client.post(f"/api/chats/{chat['id']}/messages", json={"text": "How many hours should adults sleep per night?"})
    proposed = client.post(
        f"/api/chats/{chat['id']}/messages",
        json={"text": "Adults over 65 need seven to eight hours of sleep.", "mode": "update"},
    ).json()
    assert proposed["messages"][-1]["kind"] == "confirm"
    assert client.get("/api/knowledge").json()["items"] == []
    client.post(f"/api/chats/{chat['id']}/confirm", json={"decision": "save"})
    assert len(client.get("/api/knowledge").json()["items"]) == 1


def test_library_lists_and_removes_files(client, indexed):
    ws, _ = indexed
    library = client.get("/api/library").json()
    names = {f["id"] for f in library["folders"]}
    assert {"documents", "videos"} <= names
    removed = client.post("/api/library/file/delete", json={"path": "documents/sleep.md"})
    assert removed.status_code == 200
    assert not (ws.data_dir / "documents" / "sleep.md").exists()
    assert (ws.state_dir / "trash").exists()
    assert client.post("/api/library/file/delete", json={"path": "../citewise.toml"}).status_code >= 400


def test_openai_compatible_endpoint(client):
    assert client.get("/v1/models").json()["data"][0]["id"] == "citewise"
    body = {
        "model": "citewise",
        "messages": [{"role": "user", "content": "How many hours should adults sleep per night?"}],
    }
    reply = client.post("/v1/chat/completions", json=body).json()
    assert reply["choices"][0]["message"]["content"] and reply["citations"]
    stream = client.post("/v1/chat/completions", json={**body, "stream": True})
    assert stream.text.strip().endswith("data: [DONE]")


def test_token_is_required_when_set(indexed):
    ws, llm = indexed
    client = TestClient(create_app(Service(ws, llm=llm), tokens=frozenset({"secret"})))
    assert client.get("/api/sidebar").status_code == 401
    assert client.get("/api/sidebar", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/api/health").status_code == 200
