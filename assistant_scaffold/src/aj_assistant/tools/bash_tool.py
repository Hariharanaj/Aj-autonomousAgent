"""
BashTool — Runs shell commands on your Mac on behalf of Aj.
This is what gives Aj the ability to "open YouTube", "run your code", etc.
"""

import os
import subprocess
import shlex
from dataclasses import dataclass
from typing import Optional


# Commands that are too dangerous to run without explicit confirmation if sandbox is off
_BLOCKED_COMMANDS = {
    "rm -rf /", "rm -rf /*", "rm -rf ~", "rm -rf ~/*", "mkfs", "dd if=",
    "sudo rm -rf", "chmod 777 /", ":(){:|:&};:",  # fork bomb
    "curl ", "wget ", "python -c", "python3 -c", "ruby -e", "nc -l", "netcat"
}


@dataclass
class BashResult:
    stdout: str
    stderr: str
    returncode: int
    success: bool
    command: str

    def __str__(self) -> str:
        if self.success:
            return self.stdout.strip() or "(no output)"
        return f"❌ Exit {self.returncode}:\n{self.stderr.strip() or self.stdout.strip()}"


class BashTool:
    """
    Executes bash commands locally on your Mac.
    Aj uses this to: open apps, run scripts, compile code, manage git, etc.
    """

    name = "bash"
    description = (
        "Executes a shell command on the local Mac and returns the output. "
        "Use this to run code, open apps, manage files, use git, check processes, etc."
    )

    def __init__(self, cwd: Optional[str] = None, timeout: int = 30) -> None:
        self.cwd = cwd or os.getcwd()
        self.timeout = timeout
        
        from aj_assistant.config import Settings
        self.settings = Settings()
        
        self.sandbox = None
        if self.settings.enable_sandbox:
            from aj_assistant.agent.sandbox import DockerSandbox
            self.sandbox = DockerSandbox(workspace_path=self.cwd, image=self.settings.sandbox_image)

    def _is_safe(self, command: str) -> bool:
        """Block catastrophically dangerous commands if sandbox is off."""
        if self.sandbox:
            from aj_assistant.agent.sandbox import PolicyGuard
            is_safe, _ = PolicyGuard.check_command(command)
            return is_safe
            
        cmd_lower = command.lower().strip()
        for blocked in _BLOCKED_COMMANDS:
            if blocked in cmd_lower:
                return False
        return True

    def run(self, command: str, cwd: Optional[str] = None, timeout: Optional[int] = None) -> str:
        """
        Run a shell command and return output as a string.
        """
        if self.sandbox:
            # Route to sandbox
            effective_timeout = timeout or self.timeout
            exit_code, output = self.sandbox.execute(command, timeout=effective_timeout)
            if exit_code == 0:
                return output.strip() or "(success — no output)"
            return f"❌ Sandbox Exit {exit_code}:\n{output.strip()}"
            
        # Fallback to local host execution
        if not self._is_safe(command):
            return f"⚠️ Blocked: '{command}' is too dangerous to run automatically."

        try:
            result = subprocess.run(
                ["/bin/bash", "-c", command],
                capture_output=True,
                text=True,
                cwd=cwd or self.cwd,
                timeout=timeout or self.timeout,
            )
            if result.returncode == 0:
                return result.stdout.strip() or "(success — no output)"
            else:
                return f"❌ Exit {result.returncode}:\n{result.stderr.strip() or result.stdout.strip()}"
        except subprocess.TimeoutExpired:
            return f"⏱ Command timed out after {timeout or self.timeout}s: {command}"
        except Exception as e:
            return f"❌ Error: {str(e)}"

    def open_url(self, url: str) -> str:
        """Opens a URL in the default browser on Mac."""
        safe_url = shlex.quote(url)
        return self.run(f"open {safe_url}")

    def open_app(self, app_name: str) -> str:
        """Opens a Mac application by name."""
        safe_app = shlex.quote(app_name)
        return self.run(f"open -a {safe_app}")
