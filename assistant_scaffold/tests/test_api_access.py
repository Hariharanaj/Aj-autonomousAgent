"""Only AJ's own frontends and local non-browser clients may use the API."""

import pytest
from fastapi.testclient import TestClient

from aj_assistant.api import server

WAKE = "/api/voice/wake"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "_wake_triggered", False)
    return TestClient(server.app, base_url="http://127.0.0.1:8010")


@pytest.mark.parametrize("origin", server.ALLOWED_ORIGINS)
def test_aj_frontends_are_allowed(client, origin):
    response = client.post(WAKE, headers={"Origin": origin})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    preflight = client.options("/api/chat/stream", headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert preflight.status_code == 200


@pytest.mark.parametrize("origin", [
    "https://evil.example", "null", "", "http://localhost:3000.evil.example", "http://localhost:4000",
])
def test_other_origins_are_refused_before_anything_runs(client, origin):
    response = client.post(WAKE, headers={"Origin": origin})
    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers
    assert server._wake_triggered is False


def test_local_clients_without_an_origin_still_work(client):
    assert client.post(WAKE).status_code == 200


def test_rebound_hostnames_are_refused(client):
    assert client.post(WAKE, headers={"Host": "evil.example:8010"}).status_code == 400
    assert server._wake_triggered is False


def test_ui_can_read_guard_errors(client):
    response = client.post(WAKE, content=b"x" * (server.settings.max_request_bytes + 1),
                           headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
