"""Tests for the `kronecker-2b` system.

CPU only, with no model download: registration, the run's sizing and batching, and
the data path from a censored RelBench database to serialized and tokenized rows.
The fine-tune itself needs a GPU and the Qwen3.5-2B weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from relbench.base import Database, Table, TaskType
from relbench.tasks import task_registry
from relbench.tasks.f1 import DriverTop3Task

from relarena.models.kronecker import Kronecker2B, model, prep
from relarena.models.kronecker.prompt import LETTERS, letter_ids
from relarena.tasks import RELBENCH_V1_DATASETS, list_entity_tasks
from relarena_core.registry import registry

NAME = "kronecker-2b"
QUESTION = (
    "Question: Predict if each driver will qualify in the top-3 for a race within "
    "the next 1 month. The window is the 30 days after the prediction time."
)


def _f1_database() -> tuple[Database, pd.DataFrame]:
    drivers = pd.DataFrame(
        {
            "driverId": [0, 1, 2],
            "forename": ["Ada", "Bo", "Cy"],
            "nationality": [["British", "Irish"], None, ["German"]],
        }
    )
    qualifying = pd.DataFrame(
        {
            "qualifyId": [0, 1, 2, 3, 4, 5],
            "driverId": [0, 1, 2, 0, 1, 0],
            "date": pd.to_datetime(
                [
                    "2019-12-01",
                    "2019-12-01",
                    "2020-01-05",
                    "2020-02-02",
                    "2020-02-02",
                    "2020-03-15",
                ]
            ),
            "position": [1, 5, 2, 3, 7, 1],
            "note": ["wet", "dry", "dry", "pole before", "wet", "pole after"],
        }
    )
    db = Database(
        table_dict={
            "drivers": Table(
                df=drivers, fkey_col_to_pkey_table={}, pkey_col="driverId"
            ),
            "qualifying": Table(
                df=qualifying,
                fkey_col_to_pkey_table={"driverId": "drivers"},
                pkey_col="qualifyId",
                time_col="date",
            ),
        }
    )
    rows = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-03-01", "2020-03-01"]),
            "driverId": [0, 1],
            "qualifying": [1, 0],
        }
    )
    return db, rows


def test__registry__kronecker__is_a_binary_classification_system() -> None:
    assert registry.get(NAME) is Kronecker2B
    assert registry.kind(NAME) == "system"
    with pytest.raises(TypeError, match="no harness search space"):
        registry.search_space(NAME)
    assert Kronecker2B.supported_task_types == frozenset(
        {TaskType.BINARY_CLASSIFICATION}
    )


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (9_999, dict(batch=32, rate=2e-5, seeds=8, scan=6)),
        (10_000, dict(batch=32, rate=2e-5, seeds=8, scan=2)),
        (49_999, dict(batch=32, rate=2e-5, seeds=8, scan=2)),
        (50_000, dict(batch=64, rate=3e-5, seeds=1, scan=2)),
        (499_999, dict(batch=64, rate=3e-5, seeds=1, scan=2)),
        (500_000, dict(batch=128, rate=4e-5, seeds=1, scan=None)),
    ],
)
def test__plan__labelled_rows__size_class_changes_at_the_boundaries(
    rows: int, expected: dict
) -> None:
    assert model.plan(rows) == expected


def test__plan__mutated_result__leaves_the_classes_unchanged() -> None:
    model.plan(1)["seeds"] = 0
    assert model.plan(1)["seeds"] == 8


def test__batches__same_seed__same_updates_with_a_new_order_each_epoch() -> None:
    updates = model.batches(10, 4, seed=3, total=7)
    again = model.batches(10, 4, seed=3, total=7)
    assert all(np.array_equal(a, b) for a, b in zip(updates, again, strict=True))
    assert [len(update) for update in updates] == [4, 4, 2, 4, 4, 2, 4]
    first, second = np.concatenate(updates[:3]), np.concatenate(updates[3:6])
    assert np.array_equal(first, np.random.default_rng((3, 0)).permutation(10))
    assert np.array_equal(second, np.random.default_rng((3, 1)).permutation(10))
    assert not np.array_equal(first, second)
    other = np.concatenate(model.batches(10, 4, seed=4, total=3))
    assert not np.array_equal(first, other)


def test__microbatches__mixed_lengths__power_of_two_batches_within_the_cap() -> None:
    lengths = np.array([5, 300, 40, 40, 7, 120, 9, 60, 33, 2, 75])
    out = list(model.microbatches(range(len(lengths)), lengths, 256))
    assert out == [[1], [5, 10], [7, 2, 3, 8], [6, 4, 0, 9]]
    for batch in out:
        assert len(batch) & (len(batch) - 1) == 0
        assert len(batch) == 1 or len(batch) * lengths[batch].max() <= 256


def test__schedule__steps__linear_warmup_then_linear_decay_to_zero() -> None:
    steps = (0, 4, 9, 10, 55, 100)
    assert [model.schedule(s, 100, 10) for s in steps] == pytest.approx(
        [0.1, 0.5, 1.0, 1.0, 0.5, 0.0]
    )
    assert model.schedule(0, 1, 0) == 1.0


def test__task_spec__relbench_task__columns_window_question_and_label_class() -> None:
    spec = model.task_spec(DriverTop3Task.__new__(DriverTop3Task))
    assert spec == dict(
        entity_table="drivers",
        entity_col="driverId",
        time_col="date",
        target_col="qualifying",
        timedelta="30 days",
        description="Predict if each driver will qualify in the top-3 for a race "
        "within the next 1 month.",
        label="relbench.tasks.f1.DriverTop3Task",
    )


TABLES = {
    "rel-amazon": ["customer", "product", "review"],
    "rel-avito": [
        "AdsInfo",
        "Category",
        "Location",
        "PhoneRequestsStream",
        "SearchInfo",
        "SearchStream",
        "UserInfo",
        "VisitStream",
    ],
    "rel-event": [
        "event_attendees",
        "event_interest",
        "events",
        "user_friends",
        "users",
    ],
    "rel-f1": [
        "circuits",
        "constructor_results",
        "constructor_standings",
        "constructors",
        "drivers",
        "qualifying",
        "races",
        "results",
        "standings",
    ],
    "rel-hm": ["article", "customer", "transactions"],
    "rel-stack": [
        "badges",
        "comments",
        "postHistory",
        "postLinks",
        "posts",
        "users",
        "votes",
    ],
    "rel-trial": [
        "conditions",
        "conditions_studies",
        "designs",
        "drop_withdrawals",
        "eligibilities",
        "facilities",
        "facilities_studies",
        "interventions",
        "interventions_studies",
        "outcome_analyses",
        "outcomes",
        "reported_event_totals",
        "sponsors",
        "sponsors_studies",
        "studies",
    ],
}


def test__label_tables__every_binary_task__the_tables_its_make_table_reads() -> None:
    pytest.importorskip("polars")
    from relarena.models.kronecker import serialize

    specs = list_entity_tasks(
        RELBENCH_V1_DATASETS, task_types=frozenset({TaskType.BINARY_CLASSIFICATION})
    )
    found = {}
    for spec in specs:
        entry = task_registry[spec.dataset][spec.task]
        kind = entry[0] if isinstance(entry, tuple) else entry
        task = serialize.labeller(f"{kind.__module__}.{kind.__qualname__}")
        found[spec.dataset, spec.task] = serialize.label_tables(
            task, TABLES[spec.dataset]
        )

    # Avito's make_table names its tables by the variables it holds them in.
    assert found == {
        ("rel-amazon", "user-churn"): ["customer", "review"],
        ("rel-amazon", "item-churn"): ["product", "review"],
        ("rel-avito", "user-visits"): ["UserInfo", "VisitStream"],
        ("rel-avito", "user-clicks"): ["SearchInfo", "SearchStream", "UserInfo"],
        ("rel-event", "user-repeat"): ["event_attendees"],
        ("rel-event", "user-ignore"): ["event_attendees"],
        ("rel-f1", "driver-dnf"): ["results"],
        ("rel-f1", "driver-top3"): ["qualifying"],
        ("rel-hm", "user-churn"): ["customer", "transactions"],
        ("rel-stack", "user-engagement"): ["comments", "posts", "users", "votes"],
        ("rel-stack", "user-badge"): ["badges", "users"],
        ("rel-trial", "study-outcome"): ["outcome_analyses", "outcomes", "studies"],
    }


def test__write_database__tiny_database__serializer_layout(tmp_path: Path) -> None:
    pl = pytest.importorskip("polars")
    db, rows = _f1_database()
    spec = model.task_spec(DriverTop3Task.__new__(DriverTop3Task))

    model.write_database(tmp_path, db, spec, "driver-top3", rows)

    assert yaml.safe_load((tmp_path / "manifest.yaml").read_text()) == {
        "tables": {
            "drivers": {"pkey": "driverId", "time_col": None, "fkeys": {}},
            "qualifying": {
                "pkey": "qualifyId",
                "time_col": "date",
                "fkeys": {"driverId": "drivers"},
            },
        }
    }
    task_dir = tmp_path / "tasks" / "driver-top3"
    assert yaml.safe_load((task_dir / "manifest.yaml").read_text()) == spec
    drivers = pl.read_parquet(tmp_path / "db" / "drivers.parquet")
    assert drivers["nationality"].to_list() == ["British, Irish", None, "German"]
    qualifying = pl.read_parquet(tmp_path / "db" / "qualifying.parquet")
    assert qualifying.schema["date"] == pl.Datetime("us")
    labels = pl.read_parquet(task_dir / "train.parquet")
    assert labels.schema["date"] == pl.Datetime("us")
    assert labels["driverId"].to_list() == [0, 1]


def test__serialize_chunk__record__shows_only_rows_before_the_prediction_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("polars")
    from relarena.models.kronecker import serialize

    # The worker initializer sets the serializer's module settings, the worker's
    # records and its thread environment: restore all of them afterwards.
    for setting in ("EDGES", "TEXT", "CELL", "RULES"):
        monkeypatch.setattr(serialize, setting, getattr(serialize, setting))
    monkeypatch.setattr(prep, "_WORKER_RECORDS", None)
    monkeypatch.setenv("POLARS_MAX_THREADS", "1")
    monkeypatch.setenv("RAYON_NUM_THREADS", "1")
    db, rows = _f1_database()
    spec = model.task_spec(DriverTop3Task.__new__(DriverTop3Task))
    model.write_database(tmp_path, db, spec, "driver-top3", rows)
    prompt = model.PROMPT

    prep._init_serialize_worker(
        str(tmp_path),
        "driver-top3",
        prompt["rules"],
        [],
        [],
        prompt.get("text_cap", 10**9),
        prompt["cell_cap"],
        None,
    )
    (line,) = prep._serialize_chunk([(0, "2020-03-01", 1)])

    record = json.loads(line)
    assert record["id"] == "0@2020-03-01"
    assert record["options"] == ["Yes", "No"]
    assert record["option_ids"] == ["yes", "no"]
    assert record["answer"] == 0
    assert record["prompt"].startswith(QUESTION)
    assert "pole before" in record["prompt"]
    assert "pole after" not in record["prompt"]


def test__tokenize_chunk__records__read_back_by_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Bytes:
        """A tokenizer without a chat template whose ids are the text's bytes."""

        chat_template = None

        def __call__(self, text: str, add_special_tokens: bool) -> dict:
            return {"input_ids": list(text.encode())}

    records = [
        {"id": "0@2020-03-01", "prompt": "a", "options": ["Yes", "No"]},
        {"id": "1@2020-03-01", "prompt": "bcd", "options": ["Yes", "No"]},
    ]
    records[0].update(option_ids=["yes", "no"], answer=1)
    monkeypatch.setattr(prep, "_WORKER_TOKENIZER", Bytes())

    tokens, lengths, meta = prep._tokenize_chunk(
        [json.dumps(record) + "\n" for record in records]
    )

    (tmp_path / "s.tokens.u32").write_bytes(tokens)
    np.cumsum([0, *lengths], dtype=np.int64).tofile(tmp_path / "s.offsets.i64")
    (tmp_path / "s.meta.jsonl").write_text("".join(meta))
    split = model.Split(tmp_path, "s")
    assert split.lengths.tolist() == lengths
    assert lengths[1] - lengths[0] == 2
    first = bytes(split.tokens[split.offsets[0] : split.offsets[1]].astype(np.uint8))
    assert first.decode().endswith("\n\nAnswer: ")
    assert split.option_ids == ["yes", "no"]
    # A row without an answer (the masked test table) scores as option 0.
    assert split.answers.tolist() == [1, 0]


def test__letter_ids__tokenizer__one_distinct_token_per_letter() -> None:
    class Letters:
        def encode(self, text: str, add_special_tokens: bool) -> list[int]:
            return [ord(text)] if len(text) == 1 else [0, 0]

    assert letter_ids(Letters()) == [ord(letter) for letter in LETTERS]
