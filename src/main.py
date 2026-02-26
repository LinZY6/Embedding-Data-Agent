from __future__ import annotations

from src.agent.agent import SimpleAgent
from src.agent.memory import InMemoryStore
from src.tools.registry import ToolRegistry
from src.tools.code_writer import CodeWriterTool
from src.tools.code_executor import CodeExecutorTool


def main() -> None:
    store = InMemoryStore()
    registry = ToolRegistry()
    registry.register(CodeWriterTool())
    registry.register(CodeExecutorTool())

    agent = SimpleAgent(store=store, tools=registry)

    task = "Write a Python function that returns the first 5 Fibonacci numbers, then execute it and show the output."
    result = agent.run(task)
    print(result)


if __name__ == "__main__":
    main()
