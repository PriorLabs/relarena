"""A decision record as the model reads it: the chat prompt and the option letters.

A record (`prep._serialize_chunk`) holds the serialized evidence, the task's question
and its options; the model is asked for one option's uppercase letter.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

LETTERS = "ABCDEFGHIJKLMNOP"

SYSTEM = (
    "Choose exactly one of the listed options. Reply with only its uppercase letter."
)
VALUE_SYSTEM = "Estimate the number the criterion asks for. Reply with only the number."


def request(row: dict) -> str:
    """The user turn: the record's evidence, criterion and lettered options as JSON."""
    return json.dumps(
        dict(
            evidence=row["prompt"],
            criterion=row.get("criterion", "Choose the correct option."),
            options=dict(zip(LETTERS, row["options"], strict=False)),
        ),
        ensure_ascii=False,
    )


def value_request(row: dict) -> str:
    """The user turn for regression: evidence and criterion as JSON, with no options."""
    return json.dumps(
        dict(
            evidence=row["prompt"],
            criterion=row["criterion"],
        ),
        ensure_ascii=False,
    )


def chat(
    tokenizer: Any,
    asked: str,
    images: int = 0,
    system: str = SYSTEM,
    **options: Any,
) -> Any:
    """Apply the chat template, with `images` images before the request.

    Templates without a system role get the instruction in the user turn.
    """
    settings = dict(add_generation_prompt=True, enable_thinking=False, **options)
    user = lambda text: {  # noqa: E731
        "role": "user",
        "content": [dict(type="image")] * images + [dict(type="text", text=text)]
        if images
        else text,
    }
    try:
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, user(asked)], **settings
        )
    except ValueError:
        return tokenizer.apply_chat_template([user(f"{system}\n\n{asked}")], **settings)


def prompt_text(
    tokenizer: Any,
    asked: str,
    counts: Sequence[int] = (),
    system: str = SYSTEM,
) -> str:
    """The prompt as text.

    `counts` gives each image's number of tokens: the template writes one
    placeholder per image, which is repeated here that many times.
    """
    if not tokenizer.chat_template:
        return f"{system}\n\n{asked}\n\nAnswer: "
    text = chat(tokenizer, asked, len(counts), system=system, tokenize=False)
    if not counts:
        return text
    sizes = iter(counts)
    return re.sub(
        re.escape(tokenizer.image_token),
        lambda found: found[0] * next(sizes),
        text,
        count=len(counts),
    )


def token_ids(tokenizer: Any, row: dict, counts: Sequence[int] = ()) -> list[int]:
    """The record's prompt token ids, generation prompt included."""
    asked = request(row)
    if counts or not tokenizer.chat_template:
        text = prompt_text(tokenizer, asked, counts)
        return tokenizer(text, add_special_tokens=not tokenizer.chat_template)[
            "input_ids"
        ]
    # Transformers 5 returns a BatchEncoding unless asked for the token IDs alone.
    return chat(tokenizer, asked, return_dict=False)


def value_token_ids(tokenizer: Any, row: dict) -> list[int]:
    """The regression record's prompt token ids, asking for the number directly."""
    asked = value_request(row)
    if not tokenizer.chat_template:
        text = prompt_text(tokenizer, asked, system=VALUE_SYSTEM)
        return tokenizer(text, add_special_tokens=True)["input_ids"]
    return chat(tokenizer, asked, system=VALUE_SYSTEM, return_dict=False)


def letter_ids(tokenizer: Any) -> list[int]:
    """The token id of each option letter A-P; each must be one distinct token."""
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(item) != 1 for item in ids) or len({item[0] for item in ids}) != len(
        ids
    ):
        raise ValueError("decision model needs distinct single-token letters A-P")
    return [item[0] for item in ids]
