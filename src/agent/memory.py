from __future__ import annotations

from dataclasses import dataclass, field
from src.agent.types import Message, MemoryStore


@dataclass
class InMemoryStore(MemoryStore):
    messages: list[Message] = field(default_factory=list)

    def add(self, msg: Message) -> None:
        self.messages.append(msg)

    def all(self) -> list[Message]:
        return list(self.messages)
