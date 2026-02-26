from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Message:
    role: str
    content: str


class MemoryStore(Protocol):
    def add(self, msg: Message) -> None:
        ...

    def all(self) -> list[Message]:
        ...
