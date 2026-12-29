import atexit
import docker
import os
import re
import shlex
import tempfile
import time
import weakref
from typing import Tuple, Dict, Any, Optional

class PolicyGuard:
    """Enforces basic security rules before a command hits the sandbox."""
    
    # List of dangerous commands to block
    FORBIDDEN_COMMANDS = [
        "rm -rf /",
        "mkfs",
        "dd if=",
        ":(){ :|:& };:", # fork bomb
        "nmap",
        "nc -l",
        "netcat"
    ]
    
    @classmethod
    def check_command(cls, command: str) -> Tuple[bool, str]:
        cmd_lower = command.lower()
        
        # 1. Check against forbidden strings
        for forbidden in cls.FORBIDDEN_COMMANDS:
            if forbidden in cmd_lower:
                return False, f"Command rejected by PolicyGuard: Contains forbidden sequence '{forbidden}'"
                
        # 2. Check for potentially destructive raw disk operations
        if re.search(r'/dev/[hsv]d[a-z]', cmd_lower):
            return False, "Command rejected by PolicyGuard: Direct device access is forbidden."
            
        return True, "Command allowed."


# __del__ runs too late at interpreter shutdown to reach Docker, which would leave
# the container running. Weak references keep normal clean-up unchanged.
_live_sandboxes: "weakref.WeakSet" = weakref.WeakSet()


@atexit.register
def _cleanup_live_sandboxes() -> None:
    for sandbox in list(_live_sandboxes):
        try:
            sandbox.cleanup()
        except Exception as e:
            print(f"⚠️ Could not stop sandbox container: {e}")


# Placeholder files that document variables and hold no secrets
_ENV_TEMPLATE_SUFFIXES = (".example", ".sample", ".template")


def _is_env_file(name: str) -> bool:
    name = name.lower()     # macOS file names are case-insensitive
    if name.endswith(_ENV_TEMPLATE_SUFFIXES):
        return False
    return name in (".env", ".envrc") or name.startswith(".env.") or name.endswith(".env")


def find_env_files(workspace: str) -> Dict[str, int]:
    """
    Map each env file in the workspace (relative path) to its inode.
    A link inside the workspace is resolved, so that its target is hidden. A link
    pointing outside is skipped: the container cannot reach the target anyway.
    """
    root = os.path.realpath(workspace)
    found: Dict[str, int] = {}
    for folder, _, names in os.walk(root):
        for name in names:
            if not _is_env_file(name):
                continue
            path = os.path.realpath(os.path.join(folder, name))
            if path.startswith(root + os.sep) and os.path.isfile(path):
                found[os.path.relpath(path, root)] = os.stat(path).st_ino
    return found


class DockerSandbox:
    """
    Manages an isolated Docker container for safe agent execution.
    Mounts a specific workspace directory and executes commands inside it.
    """
    def __init__(self, workspace_path: str, image: str = "python:3.10-slim", timeout: int = 30):
        self.workspace_path = os.path.abspath(workspace_path)
        self.image = image
        self.timeout = timeout
        self.container = None
        self.client = None
        self._hidden_env_files: Dict[str, int] = {}
        
        try:
            self.client = docker.from_env()
        except Exception as e:
            print(f"⚠️ Warning: Docker is not running or accessible. Sandbox disabled. Error: {e}")
            
        # Ensure workspace exists
        os.makedirs(self.workspace_path, exist_ok=True)
        
    def start(self):
        """Starts the persistent sandbox container."""
        if not self.client:
            print("⚠️ Cannot start Sandbox: Docker client not initialized (is Docker running?).")
            return
            
        if self.container:
            return
            
        print(f"🔒 Starting Docker Sandbox (Image: {self.image}) for {self.workspace_path}")
        
        # Make sure image is pulled
        try:
            self.client.images.get(self.image)
        except docker.errors.ImageNotFound:
            print(f"📥 Pulling image {self.image}...")
            self.client.images.pull(self.image)
            
        # API keys must not be readable by commands the model writes, so an empty
        # read-only file is mounted over every env file.
        self._hidden_env_files = find_env_files(self.workspace_path)
        mounts = [
            docker.types.Mount(
                target=f"/workspace/{path}", source="/dev/null", type="bind", read_only=True
            )
            for path in sorted(self._hidden_env_files)
        ]

        self.container = self.client.containers.run(
            self.image,
            command="tail -f /dev/null", # Keep alive
            volumes={
                self.workspace_path: {'bind': '/workspace', 'mode': 'rw'}
            },
            mounts=mounts,
            working_dir='/workspace',
            detach=True,
            mem_limit='512m',
            cpu_period=100000,
            cpu_quota=50000, # Limit to 0.5 CPU
            network_mode='bridge'
        )
        _live_sandboxes.add(self)
        
    def execute(self, command: str, timeout: Optional[int] = None) -> Tuple[int, str]:
        """
        Executes a command inside the sandbox.
        Returns (exit_code, output_string)
        """
        is_safe, reason = PolicyGuard.check_command(command)
        if not is_safe:
            return 1, f"🚨 SECURITY VIOLATION: {reason}"
            
        if not self.client:
            return 1, "⚠️ Docker Sandbox is not available (Docker daemon not running)."
            
        try:
            # Mounts are fixed when a container starts. If an env file was added or
            # replaced since (editors save by replacing), it would be readable.
            if self.container and find_env_files(self.workspace_path) != self._hidden_env_files:
                self.cleanup()
            if not self.container:
                self.start()

            # Docker exec has no portable SDK timeout. The base image includes
            # coreutils, so wrap the command with a hard process deadline.
            effective_timeout = max(int(timeout or self.timeout), 1)
            exec_cmd = [
                "sh",
                "-c",
                f"timeout {effective_timeout}s sh -c {shlex.quote(command)}",
            ]
            
            result = self.container.exec_run(
                exec_cmd,
                workdir='/workspace',
                environment={"PYTHONUNBUFFERED": "1", "DEBIAN_FRONTEND": "noninteractive"}
            )
            
            exit_code = result.exit_code
            output = result.output.decode('utf-8') if result.output else ""
            
            if exit_code == 124:
                return exit_code, f"Command timed out after {effective_timeout}s."
            return exit_code, output
            
        except Exception as e:
            return 1, f"Sandbox Execution Error: {str(e)}"
            
    def cleanup(self):
        """Stops and removes the container."""
        if self.container:
            print("🛑 Stopping Docker Sandbox...")
            self.container.stop(timeout=2)
            self.container.remove(force=True)
            self.container = None

    def __del__(self):
        self.cleanup()
