"""Autonomous tasks run unattended, so they must be confirmed explicitly."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from aj_assistant.api import server

URL = "/api/autonomous-task"
TASK = {"task": "tidy the repo", "max_steps": 3}


@pytest.fixture
def temporal():
    with patch("temporalio.client.Client.connect", new_callable=AsyncMock) as connect:
        yield connect


@pytest.fixture
def client():
    return TestClient(server.app, base_url="http://127.0.0.1:8010")


@pytest.mark.parametrize("extra", [
    {}, {"confirmed": False}, {"confirmed": None}, {"confirmed": "true"},
    {"confirmed": "false"}, {"confirmed": 1},
])
def test_unconfirmed_tasks_never_reach_temporal(client, temporal, extra):
    response = client.post(URL, json={**TASK, **extra})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "confirmation_required"
    assert response.json()["task"] == TASK["task"]
    temporal.assert_not_called()


def test_confirmed_task_is_queued_unchanged(client, temporal):
    response = client.post(URL, json={**TASK, "confirmed": True})
    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    start = temporal.return_value.start_workflow
    start.assert_awaited_once()
    assert start.await_args.args[1] == TASK
