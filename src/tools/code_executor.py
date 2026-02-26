from __future__ import annotations

from src.tools.registry import Tool
from src.executor.runner import run_python


class CodeExecutorTool(Tool):
    def __init__(self) -> None:
        super().__init__(
            name="code_executor",
            description="Executes Python code in a constrained runner.",
            fn=self._execute,
        )

    def _execute(self, code: str) -> str:
        return run_python(code)
