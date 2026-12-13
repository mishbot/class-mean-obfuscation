"""Fail if a path in the README's replication map does not exist."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- replication-map:start -->", "<!-- replication-map:end -->"


def main() -> int:
    text = (ROOT / "README.md").read_text()
    block = text.split(START, 1)[1].split(END, 1)[0]
    missing = []
    for code in re.findall(r"`([^`]+)`", block):
        token = code.split()[0]
        if "/" not in token and not token.endswith((".py", ".sh", ".md", ".tex")):
            continue
        if not (ROOT / token).exists():
            missing.append(token)
    for token in missing:
        print(f"missing: {token}")
    print("ok" if not missing else f"{len(missing)} missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
