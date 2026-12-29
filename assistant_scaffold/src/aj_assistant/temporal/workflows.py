"""
Temporal Workflows — Phase 6: Distributed Execution

The AutonomousAgentWorkflow is a durable, fault-tolerant execution loop.
If the worker crashes in the middle of a 20-step task, it will resume
exactly where it left off when restarted.
"""

import json
from datetime import timedelta
from typing import List, Dict, Any

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from aj_assistant.temporal.activities import (
        agent_reason_activity,
        execute_tool_activity,
        build_context_activity
    )


@workflow.defn
class AutonomousAgentWorkflow:
    @workflow.run
    async def run(self, payload: dict) -> dict:
        """
        Durable agent loop.
        
        Args:
            payload: {
                "task": "Fix the routing bug in the frontend",
                "max_steps": 20,
                "mode": "auto"
            }
        """
        task = payload.get("task", "")
        max_steps = payload.get("max_steps", 20)
        mode = payload.get("mode", "auto")

        # 1. Build initial context (RepoMap + Memory + KG)
        # We run this as an activity because it does DB reads.
        system_prompt = await workflow.execute_activity(
            build_context_activity,
            task,
            start_to_close_timeout=timedelta(seconds=30),
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task}
        ]

        # 2. The Autonomous Loop
        for step in range(max_steps):
            # A. Reason (LLM Call)
            decision = await workflow.execute_activity(
                agent_reason_activity,
                {"mode": mode, "messages": messages},
                start_to_close_timeout=timedelta(minutes=3),
                retry_policy=RetryPolicy(maximum_attempts=3)
            )

            content = decision.get("content")
            tool_calls = decision.get("tool_calls", [])

            if content:
                messages.append({"role": "assistant", "content": content})

            # If no tools were called, the agent is done!
            if not tool_calls:
                return {
                    "status": "completed",
                    "steps": step + 1,
                    "final_response": content
                }

            # If there's no content but there are tools, append a dummy assistant message 
            # to maintain API format required by Ollama/Claude.
            if not content and tool_calls:
                 messages.append({
                     "role": "assistant", 
                     "content": f"Calling tools: {[tc['name'] for tc in tool_calls]}"
                 })

            # B. Execute Tools
            for tool_call in tool_calls:
                tool_name = tool_call["name"]
                tool_params = tool_call["parameters"]

                # Run tool execution as a separate activity so failures are isolated and retried
                tool_result = await workflow.execute_activity(
                    execute_tool_activity,
                    {"name": tool_name, "parameters": tool_params},
                    start_to_close_timeout=timedelta(minutes=5),
                    retry_policy=RetryPolicy(maximum_attempts=2)
                )

                if tool_result.get("error"):
                    output = f"Error executing {tool_name}: {tool_result['error']}"
                else:
                    output = str(tool_result.get("result", ""))

                messages.append({
                    "role": "user",
                    "content": f"Tool '{tool_name}' result:\n{output}"
                })

        return {
            "status": "max_steps_reached",
            "steps": max_steps,
            "final_response": "Hit maximum step limit."
        }
