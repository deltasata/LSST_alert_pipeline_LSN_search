"""Comment-preserving edits to ``config/pipeline.yaml``.

Discovery writes resolved values back into the config. A YAML round trip
would delete the file's comments, so lines are edited in place: the key is
found by its dotted path and only its value is replaced.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_KEY_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<key>[A-Za-z_][A-Za-z0-9_-]*):(?P<rest>.*)$")
# Bare scalars that need no quoting in YAML.
_SAFE_SCALAR_RE = re.compile(r"^[A-Za-z0-9_./:@+-]+$")
# Strings that look like something else to a YAML parser and so must be quoted.
_YAML_KEYWORDS = {
    "true", "false", "yes", "no", "on", "off", "null", "none", "~", "y", "n",
}  # fmt: skip


class KeyNotFoundError(KeyError):
    """The dotted path is not in the file; nothing is appended in its place."""


def format_scalar(value: Any) -> str:
    """Render a Python value as a YAML scalar."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if not text:
        return '""'
    if _SAFE_SCALAR_RE.match(text) and text.lower() not in _YAML_KEYWORDS:
        return text
    # json.dumps produces a double-quoted string that YAML also accepts.
    return json.dumps(text)


def _split_trailing_comment(rest: str) -> tuple[str, str]:
    """Split ``' null   # why'`` into ``(' null   ', '# why')``, respecting quotes."""
    in_single = in_double = False
    for i, char in enumerate(rest):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        # A comment marker must be at the start or preceded by whitespace.
        elif char == "#" and not in_single and not in_double and (i == 0 or rest[i - 1] in " \t"):
            return rest[:i], rest[i:]
    return rest, ""


def set_scalar(text: str, dotted_path: str, value: Any) -> str:
    """Return ``text`` with ``dotted_path`` set to ``value``. Scalars only."""
    target = dotted_path.split(".")
    lines = text.splitlines(keepends=True)
    stack: list[tuple[int, str]] = []
    out: list[str] = []
    replaced = False

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out.append(line)
            continue

        match = _KEY_RE.match(line.rstrip("\n"))
        if match is None:
            out.append(line)
            continue

        indent = len(match.group("indent").expandtabs(4))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, match.group("key")))

        if not replaced and [key for _, key in stack] == target:
            rest = match.group("rest")
            _, comment = _split_trailing_comment(rest)
            newline = "\n" if line.endswith("\n") else ""
            spacer = " " if comment else ""
            out.append(
                f"{match.group('indent')}{match.group('key')}: "
                f"{format_scalar(value)}{spacer}{comment}{newline}"
            )
            replaced = True
            continue

        out.append(line)

    if not replaced:
        raise KeyNotFoundError(f"{dotted_path!r} not found")
    return "".join(out)


def update_file(path: Path, updates: dict[str, Any]) -> list[str]:
    """Apply several scalar updates to a YAML file atomically.

    Either every key is found and the file is rewritten, or nothing is written.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    for dotted_path, value in updates.items():
        text = set_scalar(text, dotted_path, value)

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return list(updates)
