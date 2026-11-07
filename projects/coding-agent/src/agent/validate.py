"""Tiny JSON-schema subset validator for tool arguments (type, required, enum, additionalProperties)."""
from __future__ import annotations

from typing import Any

_TYPES = {"string": str, "integer": int, "boolean": bool, "number": (int, float)}


def validate_args(schema: dict, args: Any) -> list[str]:
    """Return a list of human-readable problems (empty = valid)."""
    if not isinstance(args, dict):
        return [f"arguments must be a JSON object, got {type(args).__name__}"]
    props = schema.get("properties", {})
    problems = []
    for name in schema.get("required", []):
        if name not in args:
            problems.append(f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            problems.append(f"unknown argument '{name}' (allowed: {', '.join(props) or 'none'})")
            continue
        spec = props[name]
        want = _TYPES.get(spec.get("type", ""))
        if want is not None:
            ok = isinstance(value, want)
            if spec["type"] in ("integer", "number") and isinstance(value, bool):
                ok = False
            if not ok:
                problems.append(f"argument '{name}' must be {spec['type']}, got {type(value).__name__}")
                continue
        if "enum" in spec and value not in spec["enum"]:
            problems.append(f"argument '{name}' must be one of {spec['enum']}")
    return problems
