from __future__ import annotations

from src.tools.registry import Tool
from src.prompts.templates import render_code_prompt


class CodeWriterTool(Tool):
    def __init__(self) -> None:
        super().__init__(
            name="code_writer",
            description="Writes short Python code to solve a task.",
            fn=self._write,
        )

    def _write(self, task: str) -> str:
        # Placeholder: deterministic template instead of LLM.
        _prompt = render_code_prompt(task)
        # For now, return a simple hard-coded solution.
        return (
            "def fib5():\n"
            "    a, b = 0, 1\n"
            "    out = []\n"
            "    for _ in range(5):\n"
            "        out.append(a)\n"
            "        a, b = b, a + b\n"
            "    return out\n\n"
            "print(fib5())\n"
        )
