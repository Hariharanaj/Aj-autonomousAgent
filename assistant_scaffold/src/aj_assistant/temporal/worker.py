"""
Temporal Worker — Phase 6

Connects to the Temporal server and polls the 'aj-autonomous-tasks' task queue.
Execute this script as a standalone process to scale your agent horizontally.

Usage:
    python -m aj_assistant.temporal.worker
"""

import asyncio
import os
import sys

from temporalio.client import Client
from temporalio.worker import Worker

# Force the project root onto the sys.path so modules resolve correctly
_src_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "../.."))
if _src_root not in sys.path:
    sys.path.insert(0, _src_root)

from aj_assistant.temporal.workflows import AutonomousAgentWorkflow
from aj_assistant.temporal.activities import (
    agent_reason_activity,
    execute_tool_activity,
    build_context_activity
)

_TEMPORAL_HOST = os.environ.get("TEMPORAL_HOST", "localhost:7233")


async def main():
    print(f"🔄 Connecting to Temporal Server at {_TEMPORAL_HOST}...")
    try:
        client = await Client.connect(_TEMPORAL_HOST)
    except Exception as e:
        print(f"❌ Failed to connect to Temporal: {e}")
        print("💡 Hint: Did you run `temporal server start-dev`?")
        return

    print("👷 Starting Aj Autonomous Worker...")
    worker = Worker(
        client,
        task_queue="aj-autonomous-tasks",
        workflows=[AutonomousAgentWorkflow],
        activities=[
            agent_reason_activity,
            execute_tool_activity,
            build_context_activity
        ],
    )

    print("🚀 Worker is running and polling for tasks. Press Ctrl+C to stop.")
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
