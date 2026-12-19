"""Create ``.env`` from ``.env.example`` with freshly generated secrets.

Usage::

    uv run python -m scripts.init_env

An existing ``.env`` is never overwritten: its database password and API keys
belong to the data in the Docker volume.
"""

from __future__ import annotations

import re
import secrets
import sys
import uuid

from app.config import PROJECT_ROOT


def fill_template(template: str) -> str:
    """Replace every ``<generated>`` placeholder with its own random value."""

    def generate(match: re.Match) -> str:
        is_api_key = match.group(1) is not None
        value = str(uuid.uuid4()) if is_api_key else secrets.token_hex(24)
        return (match.group(1) or "") + value

    return re.sub(r"([ps]k-lf-)?<generated>", generate, template)


def main() -> int:
    """Write ``.env`` and return the process exit code."""
    target = PROJECT_ROOT / ".env"
    template = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    try:
        with target.open("x", encoding="utf-8", newline="\n") as file:
            file.write(fill_template(template))
    except FileExistsError:
        print(f"{target} already exists and was left unchanged.", file=sys.stderr)
        return 1
    print(f"Created {target}")
    print("The Langfuse login is LANGFUSE_ADMIN_EMAIL / LANGFUSE_ADMIN_PASSWORD there.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
