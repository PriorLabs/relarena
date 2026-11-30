"""Place repeated records on their own observed timelines."""

from __future__ import annotations

from typing import Any

from . import raw
from .derive import Names


def add_index(fields: dict[str, Any], clock: str, unit: str) -> None:
    """An Index reads the existing record member alongside its ordinary features."""
    names = Names()
    names.used.update(fields)
    fields[names.take("record_index")] = {
        "type": "index",
        "query": clock,
        "granularity": unit,
    }


def position_events(fields: dict[str, Any], branches: tuple[raw.Branch, ...]) -> None:
    """Use the row clock enforced by each relation's point-in-time join."""
    for branch in branches:
        children = fields[branch.name]["fields"]
        if branch.time is not None:
            add_index(children, "occurred_at", "hours" if branch.intraday else "days")
        position_events(children, branch.nested)
