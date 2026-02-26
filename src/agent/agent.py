from __future__ import annotations

from dataclasses import dataclass

from src.agent.types import Message, MemoryStore
from src.tools.registry import ToolRegistry


@dataclass
class SimpleAgent:
    store: MemoryStore
    tools: ToolRegistry

    def run(self, task: str) -> str:
        self.store.add(Message(role="user", content=task))

        # Naive plan: always write code then execute it.
        code = self.tools.call("code_writer", task)
        self.store.add(Message(role="assistant", content=code))

        output = self.tools.call("code_executor", code)
        self.store.add(Message(role="tool", content=output))

        return output
