from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from src.sandbox.policy import is_allowed_code


def run_python(code: str) -> str:
    if not is_allowed_code(code):
        return "Execution blocked by policy."

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snippet.py"
        path.write_text(code, encoding="utf-8")

        result = subprocess.run(
            ["python", str(path)],
            capture_output=True,
            text=True,
            timeout=5,
        )

        out = result.stdout.strip()
        err = result.stderr.strip()
        if err:
            return f"Error:\n{err}"
        return out or "(no output)"
