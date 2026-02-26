from __future__ import annotations

from src.executor.runner import run_python


def test_run_python_fib() -> None:
    code = "print([0,1,1,2,3])"
    out = run_python(code)
    assert out == "[0, 1, 1, 2, 3]"
