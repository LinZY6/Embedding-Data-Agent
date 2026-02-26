# Embedding-Data-Agent

A minimal, local-first agent that can write simple code and execute it.

## Quick Start

1. Create a venv
2. Install dependencies
3. Run the demo

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.main
```

## Structure

- `src/agent/` core agent loop
- `src/tools/` built-in tools (code writing/execution)
- `src/executor/` safe execution wrapper
- `src/sandbox/` simple policy checks
- `tests/` minimal tests

