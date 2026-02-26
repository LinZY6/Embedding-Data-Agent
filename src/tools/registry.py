from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[[str], str]

    def run(self, input_text: str) -> str:
        return self.fn(input_text)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def call(self, name: str, input_text: str) -> str:
        if name not in self._tools:
            raise KeyError(f"Tool not found: {name}")
        return self._tools[name].run(input_text)
