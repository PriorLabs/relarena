"""Add sparse elapsed-time fields from explicit relational clock metadata.

The SQL observations and relationship tree stay unchanged. SMALL and MEDIUM
replace numeric anchor ages; LARGE retains them and adds only local durations.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from . import raw

__all__ = ["Record", "records", "decorate", "model"]

TEMPORAL = {"dateparts", "period"}
TIERS = {"small", "medium", "large"}


@dataclass(frozen=True)
class Record:
    """One observation scope, its row clock, and explicit age/source pairs."""

    path: tuple[str, ...]
    clock: str | None
    ages: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        """Reject malformed or ambiguous clock metadata at construction."""
        if not isinstance(self.path, tuple) or any(
            not isinstance(name, str) or not name for name in self.path
        ):
            raise ValueError(
                "Temporal record path must be a tuple of nonempty branch names"
            )
        if self.clock is not None and (
            not isinstance(self.clock, str) or not self.clock
        ):
            raise ValueError(
                f"Temporal record {self.path!r} requires a nonempty clock name or None"
            )
        if not isinstance(self.ages, tuple) or any(
            not isinstance(item, tuple)
            or len(item) != 2
            or any(not isinstance(name, str) or not name for name in item)
            for item in self.ages
        ):
            raise ValueError(
                f"Temporal record {self.path!r} requires (age, datetime) name pairs"
            )
        if len({age for age, _ in self.ages}) != len(self.ages) or len(
            {date for _, date in self.ages}
        ) != len(self.ages):
            raise ValueError(
                f"Temporal record {self.path!r} repeats an age or datetime "
                "in its recency metadata"
            )
        if any(age == date for age, date in self.ages):
            raise ValueError(
                f"Temporal record {self.path!r} cannot use an age as its own timestamp"
            )


def records(task: raw.Task) -> tuple[Record, ...]:
    """Collect clock roles and validate names before raw dictionaries can merge."""
    result: list[Record] = []

    def visit(
        path: tuple[str, ...],
        columns: tuple[raw.Col, ...],
        lookups: tuple[raw.Lookup, ...],
        branches: tuple[raw.Branch, ...],
        clock: str | None,
    ) -> None:
        projected = list(columns)
        for lookup in lookups:
            projected.extend(lookup.columns)
        names = {"as_of", "target"} if not path else set()
        kinds = {"as_of": "dateparts"} if not path else {}
        for column in projected:
            if column.name in names:
                raise ValueError(
                    f"Temporal record {path!r} has duplicate/reserved "
                    f"baseline field {column.name!r}"
                )
            names.add(column.name)
            kinds[column.name] = column.kind
        for branch in branches:
            if branch.name in names:
                raise ValueError(
                    f"Temporal record {path!r} has a branch/field name "
                    f"collision at {branch.name!r}"
                )
            names.add(branch.name)
        ages = tuple(
            (column.name, column.recency)
            for column in projected
            if column.recency is not None
        )
        record = Record(path, clock, ages)
        for age, date in ages:
            if kinds.get(age) != "number" or kinds.get(date) not in TEMPORAL:
                raise ValueError(
                    f"Temporal record {path!r} has invalid numeric "
                    f"age/timestamp metadata {(age, date)!r}"
                )
        if clock is not None and kinds.get(clock) not in TEMPORAL:
            raise ValueError(
                f"Temporal record {path!r} has no timestamp field "
                f"for its clock {clock!r}"
            )
        result.append(record)
        for branch in branches:
            visit(
                (*path, branch.name),
                (*branch.own(), *branch.columns),
                branch.lookups,
                branch.nested,
                "occurred_at" if branch.time is not None else None,
            )

    visit((), task.columns, task.lookups, task.branches, "as_of")
    return tuple(result)


def reference(scope: tuple[str, ...], endpoint: tuple[str, ...]) -> str:
    """Render one same-record or ancestor endpoint as a relative field query."""
    parent, name = endpoint[:-1], endpoint[-1]
    if scope[: len(parent)] != parent:
        raise ValueError(
            f"Duration endpoint {endpoint!r} is outside record {scope!r} "
            "and its ancestors"
        )
    member = (
        name
        if re.fullmatch(r"[^\W\d_]\w*", name)
        else "[" + json.dumps(name, ensure_ascii=False) + "]"
    )
    return "../" * (len(scope) - len(parent)) + member


def decorate(
    model: dict[str, Any], records: tuple[Record, ...], *, tier: str
) -> dict[str, Any]:
    """Return a copied model with deterministic, deduplicated temporal fields."""
    if not isinstance(tier, str) or tier not in TIERS:
        raise ValueError(
            f"Temporal schema tier must be small, medium, or large; got {tier!r}"
        )
    if (
        not isinstance(model, dict)
        or not isinstance(records, tuple)
        or any(not isinstance(item, Record) for item in records)
    ):
        raise ValueError(
            "Temporal decoration requires a model dictionary and a tuple of Records"
        )
    copied = deepcopy(model)
    nodes: dict[tuple[str, ...], dict[str, dict[str, Any]]] = {}

    def visit(node: dict[str, Any], path: tuple[str, ...]) -> None:
        fields = node.get("fields")
        if not isinstance(fields, dict):
            raise ValueError(f"Temporal record {path!r} requires a fields mapping")
        nodes[path] = fields
        for name, field in fields.items():
            if not isinstance(name, str) or not name or not isinstance(field, dict):
                raise ValueError(
                    f"Temporal record {path!r} has an invalid field definition {name!r}"
                )
            if field.get("type") == "branch":
                visit(field, (*path, name))

    visit(copied, ())
    metadata = {record.path: record for record in records}
    if len(metadata) != len(records):
        raise ValueError("Temporal metadata repeats a record path")
    if metadata.keys() != nodes.keys():
        raise ValueError(
            "Temporal record paths differ from model branches: "
            f"missing={nodes.keys() - metadata.keys()}, "
            f"extra={metadata.keys() - nodes.keys()}"
        )
    if metadata[()].clock != "as_of":
        raise ValueError("The root temporal record must use the as_of anchor clock")
    seen = set()
    for path, fields in nodes.items():
        record = metadata[path]
        if (
            record.clock is not None
            and fields.get(record.clock, {}).get("type") not in TEMPORAL
        ):
            raise ValueError(
                f"Temporal record {path!r} has no timestamp field "
                f"for clock {record.clock!r}"
            )
        for age, date in record.ages:
            if (
                fields.get(age, {}).get("type") != "number"
                or fields.get(date, {}).get("type") not in TEMPORAL
            ):
                raise ValueError(
                    f"Temporal record {path!r} has invalid numeric "
                    f"age/timestamp metadata {(age, date)!r}"
                )
            endpoints = ((*path, date), ("as_of",))
            key = tuple(sorted(endpoints))
            if key in seen:
                raise ValueError(
                    f"Temporal metadata duplicates anchor recency for {(*path, date)!r}"
                )
            seen.add(key)
            if tier != "large":
                fields[age] = {
                    **fields[age],
                    "type": "duration",
                    "query": tuple(reference(path, endpoint) for endpoint in endpoints),
                    "granularity": "days",
                }

    for path, fields in nodes.items():
        record = metadata[path]
        if record.clock is None:
            continue
        clock = (*path, record.clock)
        candidates = [
            (f"{name}_to_{record.clock}_duration", ((*path, name), clock))
            for name, field in fields.items()
            if field.get("type") in TEMPORAL and name != record.clock
        ]
        if path and tier != "large":
            ancestor = next(
                metadata[path[:depth]]
                for depth in range(len(path) - 1, -1, -1)
                if metadata[path[:depth]].clock is not None
            )
            assert ancestor.clock is not None
            candidates.append(
                (
                    f"{record.clock}_to_parent_clock_duration",
                    (clock, (*ancestor.path, ancestor.clock)),
                )
            )
        used = set(fields)
        additions = []
        for name, endpoints in candidates:
            key = tuple(sorted(endpoints))
            if key in seen:
                continue
            seen.add(key)
            additions.append(
                (
                    name,
                    {
                        "type": "duration",
                        "query": tuple(
                            reference(path, endpoint) for endpoint in endpoints
                        ),
                        "granularity": "days",
                    },
                )
            )
        if path:
            additions.append(
                (
                    f"{record.clock}_delta",
                    {
                        "type": "duration",
                        "query": (reference(path, clock),),
                        "granularity": "days",
                        "delta": True,
                    },
                )
            )
        for name, field in additions:
            candidate, index = name, 2
            while candidate in used:
                candidate = f"{name}_{index}"
                index += 1
            used.add(candidate)
            fields[candidate] = field
    return copied


def model(task: raw.Task, *, tier: str) -> dict[str, Any]:
    """Render and decorate one validated task without changing its SQL structure."""
    metadata = records(task)
    return decorate(raw.model(task), metadata, tier=tier)
