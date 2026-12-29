"""Commands in the Docker sandbox must not be able to read env files."""

import os
from unittest.mock import MagicMock, patch

import pytest

from aj_assistant.agent import sandbox as sandbox_module
from aj_assistant.agent.sandbox import DockerSandbox, find_env_files


@pytest.fixture
def docker_client():
    client = MagicMock()
    client.containers.run.return_value.exec_run.return_value = MagicMock(exit_code=0, output=b"ok")
    with patch.object(sandbox_module.docker, "from_env", return_value=client):
        yield client


def _hidden(client):
    mounts = client.containers.run.call_args.kwargs["mounts"]
    assert all(m["Source"] == "/dev/null" and m["ReadOnly"] for m in mounts)
    return [m["Target"] for m in mounts]


def test_env_files_are_found_and_templates_are_not(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in (".env", ".env.local", ".ENV.prod", "prod.env", ".envrc", "sub/.env",
                 ".env.example", ".env.sample", "environment.py", "env"):
        (tmp_path / name).write_text("x")
    assert set(find_env_files(str(tmp_path))) == {
        ".env", ".env.local", ".ENV.prod", "prod.env", ".envrc", os.path.join("sub", ".env"),
    }


def test_linked_env_files(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "outside").write_text("x")
    (workspace / "secrets.txt").write_text("x")
    (workspace / ".env").symlink_to(workspace / "secrets.txt")
    (workspace / ".env.local").symlink_to(tmp_path / "outside")
    assert set(find_env_files(str(workspace))) == {"secrets.txt"}


def test_container_starts_with_env_files_hidden(tmp_path, docker_client):
    (tmp_path / ".env").write_text("KEY=1")
    assert DockerSandbox(str(tmp_path)).execute("ls") == (0, "ok")
    assert _hidden(docker_client) == ["/workspace/.env"]


def test_new_or_replaced_env_file_restarts_the_container(tmp_path, docker_client):
    box = DockerSandbox(str(tmp_path))
    box.execute("ls")
    box.execute("ls")
    assert docker_client.containers.run.call_count == 1

    (tmp_path / ".env").write_text("KEY=1")
    box.execute("ls")
    assert docker_client.containers.run.call_count == 2
    assert _hidden(docker_client) == ["/workspace/.env"]

    (tmp_path / "new").write_text("KEY=2")
    os.replace(tmp_path / "new", tmp_path / ".env")
    box.execute("ls")
    assert docker_client.containers.run.call_count == 3


def test_running_containers_are_stopped_at_exit(tmp_path, docker_client):
    box = DockerSandbox(str(tmp_path))
    box.execute("ls")
    sandbox_module._cleanup_live_sandboxes()
    docker_client.containers.run.return_value.remove.assert_called_once()
    assert box.container is None
