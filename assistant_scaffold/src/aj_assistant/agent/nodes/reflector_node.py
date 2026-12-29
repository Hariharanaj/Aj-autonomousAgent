"""
Reflector Node — Phase 1: LangGraph State-Machine

The "brain" of the state machine. After every tool execution, this node:
  1. Checks if the task is DONE → route to END
  2. Checks if a tool verification FAILED → route to "retry" or "ask_user"
  3. Checks if max steps exceeded → route to "ask_user"
  4. Otherwise → route back to "planner" for the next step

This replaces the brittle "while step_count < MAX_STEPS" logic in
the old loop.py with an explicit, traceable decision graph.
"""

MAX_RETRIES   = 5    # Max consecutive failures before asking the user (was 3)
MAX_STEPS     = 20   # Max total steps before halting (was 12)


def reflector_node(state: dict) -> dict:
    """
    LangGraph Node: Reflector
    ─────────────────────────────────────────────────────────
    Input state keys:  is_done, verification_failures, retry_count,
                       step_count, done_summary, last_tool_result
    Output state keys: route, retry_count, step_count, final_response,
                       ask_user_message
    """
    is_done               = state.get("is_done", False)
    done_summary          = state.get("done_summary", "")
    verification_failures = state.get("verification_failures", [])
    retry_count           = state.get("retry_count", 0)
    step_count            = state.get("step_count", 0) + 1
    last_tool_result      = state.get("last_tool_result", "")

    # ── Case 1: Task is complete ──────────────────────────────────────────────
    if is_done:
        return {
            **state,
            "step_count":     step_count,
            "route":          "done",
            "final_response": done_summary or last_tool_result,
        }

    # ── Case 2: Verification failure (file_write went wrong) ─────────────────
    if verification_failures:
        new_retry_count = retry_count + 1
        if new_retry_count >= MAX_RETRIES:
            fail_summary = "; ".join(f.detail for f in verification_failures)
            return {
                **state,
                "step_count":       step_count,
                "retry_count":      new_retry_count,
                "route":            "ask_user",
                "ask_user_message": (
                    f"⚠️ Task failed after {MAX_RETRIES} attempts.\n"
                    f"Issue: {fail_summary}\n"
                    "Please check the file path and permissions, then try again."
                ),
            }
        # Still have retries left — go back to planner with the failure context
        fail_context = "; ".join(f.detail for f in verification_failures)
        return {
            **state,
            "step_count":        step_count,
            "retry_count":       new_retry_count,
            "route":             "retry",
            "last_tool_result":  (
                f"[✗ VERIFICATION FAILED — retry {new_retry_count}/{MAX_RETRIES}]\n"
                f"{fail_context}\n"
                "Re-examine your approach and try again."
            ),
        }

    # ── Case 3: Tool call was executed with an error string ───────────────────
    tool_failed = (
        last_tool_result.startswith("Error:")
        or last_tool_result.startswith("❌")
        or last_tool_result.startswith("[MCP Error]")
    )
    if tool_failed:
        new_retry_count = retry_count + 1
        if new_retry_count >= MAX_RETRIES:
            return {
                **state,
                "step_count":       step_count,
                "retry_count":      new_retry_count,
                "route":            "ask_user",
                "ask_user_message": (
                    f"⚠️ Tool error after {MAX_RETRIES} attempts: {last_tool_result}\n"
                    "Please clarify your request."
                ),
            }
        return {
            **state,
            "step_count":    step_count,
            "retry_count":   new_retry_count,
            "route":         "retry",
        }

    # ── Case 4: Max steps exceeded ────────────────────────────────────────────
    if step_count >= MAX_STEPS:
        return {
            **state,
            "step_count":       step_count,
            "route":            "ask_user",
            "ask_user_message": (
                f"⚠️ Reached the {MAX_STEPS}-step limit. "
                "The task may be incomplete — let me know if you'd like to continue."
            ),
        }

    # ── Case 5: No tool was called but no DONE either (conversational reply) ──
    if not state.get("tool_call_obj"):
        return {
            **state,
            "step_count":     step_count,
            "route":          "done",
            "final_response": state.get("raw_response", ""),
        }

    # ── Default: Everything OK — continue to next planner step ───────────────
    return {
        **state,
        "step_count":  step_count,
        "retry_count": 0,              # Reset retry count on success
        "route":       "continue",
    }
