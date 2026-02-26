from __future__ import annotations

import re

BLOCKLIST = [
    r"import\s+os",
    r"import\s+sys",
    r"subprocess",
    r"socket",
]


def is_allowed_code(code: str) -> bool:
    for pattern in BLOCKLIST:
        if re.search(pattern, code):
            return False
    return True
