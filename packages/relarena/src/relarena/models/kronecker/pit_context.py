"""The December 2014 base checkpoint and its 2,048-token prompt budget."""

from __future__ import annotations

import re
from typing import Any

from relarena.models.kronecker import prompt

MODEL = "Diamegs/PIT-4B-201412"
REVISION = "b5403d6fa0dd5cbc3d0619dbf49605935fd28437"
LIMIT = 2048
DATE = r"\d{4}-\d{2}-\d{2}"
STAMP = re.compile(rf"^- ({DATE}) \(.*? d\)")
SAME_DATE = re.compile(rf", all dated ({DATE}) \([\d,]+ d\)$")


def tokenizer(revision: str | None = REVISION) -> Any:
    """Load the right-padded PIT tokenizer."""
    from transformers import AutoTokenizer

    if revision != REVISION:
        raise ValueError("Unexpected PIT tokenizer revision")
    tok = AutoTokenizer.from_pretrained(
        MODEL,
        revision=revision,
        code_revision=revision,
        trust_remote_code=True,
        padding_side="right",
    )
    if tok.chat_template or tok.padding_side != "right":
        raise ValueError("Expected the PIT base tokenizer with right padding")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if tok.pad_token_id is None:
        raise ValueError("PIT needs an existing padding or EOS token")
    return tok


def history(lines: list[str]) -> list[int]:
    """Order listed rows by date, reversing display order on ties."""
    result = []
    listing, shared = False, None
    for i, line in enumerate(lines):
        if line.startswith("## "):
            listing = not any(
                part in line
                for part in (
                    ": the entity",
                    "## the question asked at earlier times",
                    "## labels known before",
                    "## earlier labels of this ",
                )
            )
            shared = SAME_DATE.search(line)
        elif listing and (line == "-" or line.startswith("- ")):
            match = STAMP.match(line) or shared
            result.append((match[1] if match else "9999-12-31", -i))
    return [-index for _, index in sorted(result)]


def shorten(lines: list[str], cap: int) -> list[str]:
    """Shorten text fields on the entity and shared-value lines."""
    out = []
    entity = False
    for line in lines:
        if line.startswith("## "):
            entity = ": the entity" in line
        prefix = next(
            (
                p
                for p in ("in every row: ", "in each row below: ")
                if line.startswith(p)
            ),
            "",
        )
        if prefix or (entity and not line.startswith("## ")):
            fields = line[len(prefix) :].split(" | ")
            for i, cell in enumerate(fields):
                key, sep, value = cell.partition(": ")
                if (
                    sep
                    and len(value) > cap
                    and not re.fullmatch(r"[-+0-9.eE,]+", value)
                ):
                    fields[i] = key + sep + value[:cap] + " […]"
            line = prefix + " | ".join(fields)
        out.append(line)
    return out


def encode_pit(tok: Any, row: dict) -> list[int]:
    """Fit one decision or regression prompt into the PIT context."""
    if (row["options"], row["option_ids"]) not in [
        (["Yes", "No"], ["yes", "no"]),
        ([], []),
    ]:
        raise ValueError("Expected A=Yes and B=No")
    tokenize = prompt.token_ids if row["options"] else prompt.value_token_ids
    ids = tokenize(tok, row)
    if len(ids) <= LIMIT:
        return ids

    lines = row["prompt"].split("\n")
    remove = history(lines)

    def encode(kept: list[str]) -> list[int]:
        return tokenize(tok, dict(row, prompt="\n".join(kept)))

    def remaining(n: int) -> list[str]:
        dropped = set(remove[:n])
        return [line for i, line in enumerate(lines) if i not in dropped]

    lo, hi = 0, len(remove)
    if hi:
        ids = encode(remaining(hi))
        if len(ids) <= LIMIT:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                candidate = encode(remaining(mid))
                if len(candidate) <= LIMIT:
                    hi, ids = mid, candidate
                else:
                    lo = mid
            return ids
    kept = remaining(len(remove))
    for cap in (1024, 512, 256, 128, 64, 32, 16, 8):
        ids = encode(shorten(kept, cap))
        if len(ids) <= LIMIT:
            return ids
    compact = "\n".join(shorten(kept, 8))
    for budget in (4800, 3200, 2000, 1200, 512, 192, 64):
        text = compact
        if len(text) > budget:
            text = text[: budget // 2] + " […] " + text[-budget // 2 :]
        ids = encode([text])
        if len(ids) <= LIMIT:
            return ids
    raise ValueError("PIT criterion exceeds context")
