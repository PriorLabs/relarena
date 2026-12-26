"""CPU tests for Kronecker-2B data preparation, training and prediction rules."""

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


def test__registry__kronecker__supports_classification_and_regression() -> None:
    assert registry.get(NAME) is Kronecker2B
    assert registry.kind(NAME) == "system"
    with pytest.raises(TypeError, match="no harness search space"):
        registry.search_space(NAME)
    assert Kronecker2B.supported_task_types == frozenset(
        {TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION}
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


def test__duplicate_groups__matching_partitions__prefers_descriptive_text() -> None:
    pl = pytest.importorskip("polars")
    from relarena.models.kronecker import serialize

    frame = pl.DataFrame(
        {
            "key": [1, 1, 2, 2, None, None],
            "code": [10, 10, 20, 20, None, None],
            "short": ["A", "A", "B", "B", None, None],
            "name": ["Apple", "Apple", "Berry", "Berry", None, None],
            "crossed": [1, 2, 1, 2, None, None],
            "other_nulls": [None, None, 1, 1, 2, 2],
            "constant": [1, 1, 1, 1, None, None],
            "also_constant": [2, 2, 2, 2, None, None],
            "unique": [1, 2, 3, 4, None, None],
            "also_unique": [4, 3, 2, 1, None, None],
        }
    )
    assert serialize.duplicate_groups(frame, {"key"}) == [["name", "short", "code"]]


def test__duplicate_groups__late_mismatch__keeps_both_columns() -> None:
    pl = pytest.importorskip("polars")
    from relarena.models.kronecker import serialize

    frame = pl.DataFrame(
        {"code": [1, 2] * 100_000 + [1], "name": ["A", "B"] * 100_000 + ["B"]}
    )
    assert serialize.duplicate_groups(frame, set()) == []


def test__serialize__duplicates__fixed_within_each_split(tmp_path: Path) -> None:
    pytest.importorskip("polars")
    from relarena.models.kronecker import serialize

    db, rows = _f1_database()
    spec = model.task_spec(DriverTop3Task.__new__(DriverTop3Task))
    table = db.table_dict["qualifying"]
    frame = table.df.copy()
    frame["code"] = [1, 2, 2, 3, 1, 4]
    frame["grid"] = [1, 2, 2, 3, 1, 1]  # Matches note only through February.
    frame["url"] = [f"https://example.org/{n}" for n in frame["code"]]
    frame["guid"] = [f"{n:032x}" for n in frame["code"]]

    for split, data, expected in (
        ("inner", frame.iloc[:-1], ["position", "note"]),
        ("outer", frame, ["position", "note", "grid"]),
    ):
        table.df = data
        root = tmp_path / split
        model.write_database(root, db, spec, "driver-top3", rows)
        records = serialize.Records(root, "driver-top3")
        for date in ("2020-01-01", "2020-03-01", "2020-04-01"):
            columns = records.decide(pd.Timestamp(date))["columns"]
            assert columns["qualifying"] == expected


def test__serialize__many_distinct_integers__numeric_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("polars")
    from relarena.models.kronecker import serialize

    db, rows = _f1_database()
    db.table_dict["qualifying"].df = pd.DataFrame(
        {
            "qualifyId": range(1001),
            "driverId": 0,
            "date": pd.Timestamp("2020-02-01"),
            "count": range(1001),
        }
    )
    spec = model.task_spec(DriverTop3Task.__new__(DriverTop3Task))
    model.write_database(tmp_path, db, spec, "driver-top3", rows)
    monkeypatch.setattr(serialize, "RULES", {"once", "sparse"})
    records = serialize.Records(tmp_path, "driver-top3")
    prompt = records.record(0, pd.Timestamp("2020-03-01"))["prompt"]
    assert "count: mean 500, min 0, max 1,000" in prompt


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


def test__fit_knots__discrete_and_continuous__hybrid_grid() -> None:
    discrete = np.array([0.0] * 95 + [1.0, 2.0, 5.0, 10.0])
    assert model.fit_knots(discrete, max_bins=64).tolist() == [0.0, 1.0, 2.0, 5.0, 10.0]

    zero_inflated = np.concatenate([np.zeros(950), np.linspace(1.0, 100.0, 100)])
    knots = model.fit_knots(zero_inflated, max_bins=64)
    assert knots[0] == 0.0
    assert knots[-1] == pytest.approx(100.0)
    assert np.all(np.diff(knots) > 0)
    assert 32 <= len(knots) <= 96

    constant = np.full(10, 3.5)
    assert model.fit_knots(constant).tolist() == [3.5, 4.5]


def test__dense_knots__training_support__includes_uniform_and_hybrid_grids() -> None:
    targets = np.array([0.0, 0.0, 1.0, 5.0, 10.0])
    grid = np.linspace(0.0, 10.0, 129, dtype=np.float32)
    np.testing.assert_array_equal(model.dense_knots(targets), np.union1d(grid, targets))
    values = np.arange(1024, dtype=np.float32) ** 2
    dense = model.dense_knots(values)
    assert np.isin(model.fit_knots(values, max_bins=256), dense).all()
    assert np.all(np.diff(dense) > 0)


def test__select_length__contiguous_plateaus__averages_seed_ends() -> None:
    early = {10: [2] * 4, 20: [1, 1, 4, 4], 30: [3] * 4, 40: [2] * 4}
    late = {10: [5] * 4, 20: [4] * 4, 30: [1] * 4, 40: [4] * 4}
    assert model.select_length([early])[1] == 20
    assert model.select_length([late])[1] == 30
    mean, step = model.select_length([early, late])
    assert min(mean, key=mean.get) == 30
    assert step == 25


def test__select_length__repeated_entities__clusters_paired_losses() -> None:
    curve = {10: [2] * 4, 20: [1, 1, 6, 6]}
    assert model.select_length([curve])[1] == 10
    assert model.select_length([curve], np.array([5, 5, 9, 9]))[1] == 20
    assert model.select_length([curve], np.zeros(4))[1] == 10


def test__select_length__uneven_checks__preserves_fractional_mean() -> None:
    curves = [{2: 0.0, 6: 0.1, 7: 1.0}, {2: 10.0, 6: 0.1, 7: 0.0, 8: -1.0}]
    mean, step = model.select_length(curves)
    assert list(mean) == [2, 6, 7]
    assert step == 4.5


def test__select_regression_decoder__between_checks__uses_nearest_earlier_tie() -> None:
    probs = {
        42: {"1": np.array([[0.9, 0.1]]), "2": np.array([[0.85, 0.15]])},
        43: {"1": np.array([[0.2, 0.8]]), "2": np.array([[0.9, 0.1]])},
    }
    decoder, step, curve = model.select_regression_decoder(
        probs, np.array([0.1]), np.array([0, 1]), [2, 1]
    )
    assert min(curve, key=curve.get) == 2
    assert (decoder, step) == ("disc", 1.5)


def test__select_regression_decoder__paired_errors__selects_plateau_end() -> None:
    values = {"1": [0.6] * 4, "2": [0.52, 0.52, 0.72, 0.72], "3": [0.61] * 4}
    probs = {42: {k: np.column_stack([1 - np.array(p), p]) for k, p in values.items()}}
    decoder, step, curve = model.select_regression_decoder(
        probs, np.zeros(4), np.array([0, 1]), [1, 2, 3]
    )
    assert min(curve, key=curve.get) == 1
    assert (decoder, step) == ("exp", 2)


def test__two_hot_encode__targets__exact_linear_interpolation() -> None:
    knots = np.array([0.0, 1.0, 5.0, 10.0])
    y = np.array([-2.0, 0.0, 2.0, 7.5, 15.0])
    enc = model.two_hot_encode(y, knots)
    assert enc.shape == (5, 4)
    assert np.allclose(enc.sum(axis=1), 1.0)
    assert np.allclose(enc @ knots, np.clip(y, 0.0, 10.0))
    assert enc[2].tolist() == pytest.approx([0.0, 0.75, 0.25, 0.0])


def test__discrete_median_decode__probs__exact_knot_median() -> None:
    knots = np.array([0.0, 1.0, 4.0, 10.0])
    probs = np.array(
        [
            [0.6, 0.2, 0.1, 0.1],
            [0.2, 0.25, 0.3, 0.25],
            [0.1, 0.1, 0.1, 0.7],
        ]
    )
    assert model.discrete_median_decode(probs, knots).tolist() == [0.0, 4.0, 10.0]


def test__cumbce__prior_logits_and_extreme_logits__normalized_and_finite() -> None:
    torch = pytest.importorskip("torch")
    knots = np.array([0.0, 1.0, 4.0, 12.0])
    y = np.array([0.0, 0.0, 0.5, 2.5, 8.0, 12.0])
    targets = model.two_hot_encode(y, knots)
    weights = model.cumbce_interval_weights(targets, knots)
    p_emp = targets.mean(axis=0).astype(np.float64)
    prior_logits = torch.tensor(
        np.broadcast_to(np.log(p_emp + 1e-6), targets.shape).copy(),
        dtype=torch.float32,
    )
    loss_at_prior = model.cumulative_ordinal_bce_loss_sum(
        prior_logits,
        torch.from_numpy(targets),
        torch.from_numpy(weights),
    ) / len(y)
    assert float(loss_at_prior) == pytest.approx(1.0, rel=1e-3)

    extreme = torch.tensor([[100.0, -100.0, -100.0, -100.0]], requires_grad=True)
    loss = model.cumulative_ordinal_bce_loss_sum(
        extreme,
        torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        torch.from_numpy(weights),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert extreme.grad is not None and torch.isfinite(extreme.grad).all()


def test__select_regression_decoder__seed_probs__chooses_mean_or_median() -> None:
    knots = np.array([0.0, 1.0, 10.0])
    seed_probs = {
        42: {
            "10": np.array(
                [[0.6, 0.2, 0.2], [0.6, 0.2, 0.2], [0.6, 0.2, 0.2], [0.0, 0.5, 0.5]]
            ),
            "20": np.array(
                [[0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.0, 0.5, 0.5]]
            ),
        }
    }
    # Continuous interior target 5.0 favors expectation (`exp`) at step 20 (MAE 0.20).
    decoder, step, mae = model.select_regression_decoder(
        seed_probs, np.array([0.0, 0.0, 0.0, 5.0]), knots, [10, 20]
    )
    assert (decoder, step) == ("exp", 20)
    assert mae[20] == pytest.approx(0.2)

    # Both checks have zero median error, so the plateau spans both.
    decoder_d, step_d, mae_d = model.select_regression_decoder(
        seed_probs, np.array([0.0, 0.0, 0.0, 1.0]), knots, [10, 20]
    )
    assert (decoder_d, step_d) == ("disc", 20)
    assert mae_d == {10: 0.0, 20: 0.0}


def test__within_budget__token_lengths__caps_seeds_or_shortens_scan() -> None:
    class FakeSplit:
        def __init__(self, lengths: np.ndarray) -> None:
            self.lengths = lengths

    base = dict(batch=32, rate=6e-5, seeds=8, scan=2)
    train = FakeSplit(np.full(10_000, 8_000, dtype=np.int64))
    check = FakeSplit(np.full(1_000, 8_000, dtype=np.int64))
    trimmed = model.within_budget(base, train, check, rows=12_000, test_rows=2_000)
    assert 1 <= trimmed["seeds"] < 8
    assert trimmed["scan"] == 2

    huge = FakeSplit(np.full(40_000, 20_000, dtype=np.int64))
    shortened = model.within_budget(base, huge, check, rows=50_000, test_rows=5_000)
    assert shortened["seeds"] == 1
    assert 0.0 < shortened["scan"] < 2.0


def test__tokenize_chunk__regression_record__preserves_value_in_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Bytes:
        chat_template = None

        def __call__(self, text: str, add_special_tokens: bool) -> dict:
            return {"input_ids": list(text.encode())}

    records = [
        {
            "id": "0@2020-03-01",
            "prompt": "driver history",
            "criterion": "Predict average finishing position.",
            "options": [],
            "option_ids": [],
            "answer": 0,
            "value": 4.25,
        },
        {
            "id": "1@2020-03-01",
            "prompt": "masked test row",
            "criterion": "Predict average finishing position.",
            "options": [],
            "option_ids": [],
            "answer": 0,
        },
    ]
    monkeypatch.setattr(prep, "_WORKER_TOKENIZER", Bytes())

    tokens, lengths, meta = prep._tokenize_chunk(
        [json.dumps(record) + "\n" for record in records]
    )
    (tmp_path / "reg.tokens.u32").write_bytes(tokens)
    np.cumsum([0, *lengths], dtype=np.int64).tofile(tmp_path / "reg.offsets.i64")
    (tmp_path / "reg.meta.jsonl").write_text("".join(meta))

    split = model.Split(tmp_path, "reg")
    assert split.option_ids == []
    assert split.values[0] == pytest.approx(4.25)
    assert np.isnan(split.values[1])
    first = bytes(split.tokens[split.offsets[0] : split.offsets[1]].astype(np.uint8))
    assert "Estimate the number" in first.decode()


def test__publish__file__moves_atomically(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    dst = tmp_path / "sub" / "dst.bin"
    src.write_bytes(b"payload")
    model._publish(src, dst)
    assert not src.exists()
    assert dst.read_bytes() == b"payload"
