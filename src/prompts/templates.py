from __future__ import annotations


def render_code_prompt(task: str) -> str:
    return (
        "You are a code-writing tool. Produce a short Python snippet for the task.\n"
        f"Task: {task}\n"
    )
