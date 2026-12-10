# ruff: noqa
"""Any RelBench entity-classification row as text, from the database and task manifests alone.

    python -m relarena.models.kronecker.serialize <database dir> <task> [<entity> <YYYY-MM-DD>]

`model.write_database` writes the censored database in the layout it reads (db/<table>.parquet, manifest.yaml,
tasks/<task>/, the task manifest being `model.task_spec`).

Nothing here names a table or a column of a particular database. What a record shows:
- the entity's own row;
- the rows of every table that points at the entity, each with the rows it points at inlined, and those rows'
  own parents a step further (grandparents; never the entity's own row again); many rows are summarized
  (count, dates, windows, numbers, frequent values) and the latest are listed;
- the rows that point at those rows of the entity's, other than its own (grandchildren);
- for the latest row of each dated table that points at the entity, each row it points at with the other rows
  that point at that one in the last WINDOW task windows, at most the latest MANY (siblings: the other rows of
  the same linked row, such as a team's or a race's);
- labels whose window closed before the prediction time: the entity's own earlier labels, and those of other
  entities linked to it through a link table (a table of two or more keys and at most one other column).
RULES chooses which of grandparents, grandchildren and siblings a record shows, and how it says it; with none
it is the record of 2026-11-27:
- question: the record opens with the task's question, so the rows are read knowing what is asked;
- once: a value that every row of a section shares is written once, and so is one that its listed rows share; a row
  that several listed rows point at is inlined in full at the first of them, numbered, and named by its table and
  number at the others;
- ages: each listed row gives its age in days;
- windows: beside the mean of one of the table's own numbers over all rows, its mean over each recent span of
  task windows the section counts rows in;
- series: one of the table's own numbers also as a line of its latest SERIES values, newest first: a column over
  time reads more easily along one line than down the listed rows;
- focus: the task's label query names the tables its label is read from, and detail is kept for those: any other table
  gets no recent means and no series, and one that points at the entity with more than LISTED rows lists only the
  latest NEAR after its summary;
- lasting: siblings only through undated rows (a team lasts; a race is one moment), their rows bare (nothing
  inlined) and NEAR of them listed: the further from the entity, the less is said;
- kin: the labels of the other entities whose rows of the last WINDOW windows point at the same undated row
  (what link tables give, through any table);
- past: earlier labels (the entity's, and other entities') come from the database, not from the label tables: the
  task's own label (its RelBench class's make_table) is computed at each of the PAST windows before the prediction
  time, from the rows dated before it alone. The label tables hold no test labels, so their labels are months old in a training record and years old
  in a test record; the database's answers are as fresh in every split.
- sparse: a number column that is zero in most of its table's rows (word counts, rare events, flags) is written
  sparsely: a row leaves its zero out, and a summary gives such columns' non-zero means on one line per table;
- unlabelled: no earlier label is shown, neither the entity's own nor its link-table neighbours' (an ablation:
  what a record does without the stale labels and without the fresh ones).
Every row of a dated table that a record shows or counts is dated strictly before the prediction time, as
RelBench's leaderboard requires; undated tables are shown whole. How a table is shown (which columns, which
are long text, codes or digests) is decided for each prediction time from those same rows. Key columns are
left out (an identifier says nothing and invites lookup), and so are columns of links (URLs) and number columns
that only code a text column of the same table; columns of digests or GUIDs are left out of dated tables and shown
as how many rows share a value in undated ones.
"""

import collections
import importlib
import inspect
import itertools
import re
import statistics
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import yaml

LISTED, TEXT, CELL, LINKS, TOP = (
    8,
    4000,
    120,
    4,
    4,
)  # rows listed per table, characters of a text value (entity, listed row), linked entities shown one by one, frequent values
WINDOW, MANY, NEAR = (
    13,
    1000,
    3,
)  # a linked row's other rows: those of the last 13 task windows, at most the latest 1,000; listed under "lasting"
PAST, SERIES = (
    20,
    12,
)  # earlier windows the task's question is asked of under "past"; values of a number's series
RULES = {"grandparents", "grandchildren", "siblings"}
EDGES = None  # a regression task's bin edges (bins() of its training labels): its options are their ranges; None for yes/no
NONE = np.array([], dtype=np.int64)


def bins(values, k=16):
    """Edges cutting `values` into at most `k` bins, each (previous edge, edge], the last above every edge: a value held
    by more than 1/k of them is an edge of its own (a mass of zeros is one bin), the rest are cut at their quantiles."""
    v = np.asarray(values, dtype=np.float64)
    found, n = np.unique(v, return_counts=True)
    heavy = found[n > len(v) / k]
    rest = v[~np.isin(v, heavy)]
    m = k - len(heavy)
    cuts = (
        np.quantile(rest, np.arange(1, m) / m, method="inverted_cdf")
        if len(rest) and m > 1
        else []
    )
    edges = np.unique(np.r_[heavy, cuts])
    return (
        edges[:-1] if len(edges) and not (v > edges[-1]).any() else edges
    )  # no empty last bin


def bin_of(values, edges):
    """Each value's bin: that of the first edge at or above it, else the last."""
    return np.searchsorted(edges, np.asarray(values, dtype=np.float64), side="left")


def ranges(edges):
    """A regression task's options: each bin's range of values."""
    shown = [f"{e:,.0f}" if float(e).is_integer() else f"{e:.6g}" for e in edges]
    if not shown:
        return ["any value"]
    return [
        f"at most {shown[0]}",
        *(
            f"more than {a}, at most {b}"
            for a, b in zip(shown, shown[1:], strict=False)
        ),
        f"more than {shown[-1]}",
    ]


def summary(labels):
    """What some labels say together: the share positive, or a regression task's mean."""
    return (
        f"mean {value(float(np.mean(labels)), CELL)}"
        if EDGES is not None
        else f"{np.mean(labels):.0%} positive"
    )


def answer(label):
    return value(float(label), CELL) if EDGES is not None else str(int(label))


def wordy(column):
    return not (
        column.dtype.is_numeric()
        or column.dtype.is_temporal()
        or column.dtype == pl.Boolean
    )


def numeric(column):
    return (
        column.dtype.is_numeric() or column.dtype == pl.Boolean
    )  # a yes/no column is summarized by its mean


def distinct(column):
    return column.drop_nulls().n_unique()


def shown(frame, keys, time):
    """The columns a record shows of a table: not keys, not the time, and not a number that codes a text column
    (each number goes with one text, and there are about as many numbers as texts)."""
    columns = [c for c in frame.columns if c not in keys and c != time]
    words = [c for c in columns if wordy(frame[c])]
    sample = frame.head(200_000)
    codes = lambda c, w: (
        sample.select(c, w).unique().height
        <= 1.02 * distinct(sample[c])
        <= 1.25 * 1.02 * distinct(sample[w])
    )  # noqa: E731
    coded = {
        c
        for c in columns
        if c not in words
        and frame[c].dtype.is_integer()
        and distinct(sample[c]) > 1
        and any(codes(c, w) for w in words)
    }
    return [c for c in columns if c not in coded]


def hashed(column):
    """A column of hexadecimal digests or GUIDs (anonymized or random values): only how many rows share a value says
    anything."""
    sample = column.drop_nulls().cast(pl.String).head(1000)
    return (
        len(sample) > 0
        and sample.str.contains(r"^\{?[0-9a-fA-F]{8,}(-[0-9a-fA-F]{4,})*\}?$").mean()
        > 0.9
        and sample.str.count_matches(r"[0-9a-fA-F]").median() >= 16
    )


def linked(column):
    """A column of links (URLs): an address, not something the row says."""
    sample = column.drop_nulls().cast(pl.String).head(1000)
    return (
        len(sample) > 0
        and sample.str.contains(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*://|www\.)\S+$").mean()
        > 0.9
    )


def lookup(column):
    """Each value of `column`, to the positions of its rows in table order."""
    found = (
        pl.DataFrame({"key": column, "at": np.arange(len(column))})
        .drop_nulls("key")
        .sort("key", maintain_order=True)
    )
    keys, order = found["key"].to_numpy(), found["at"].to_numpy()
    if not len(keys):
        return {}
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return {
        k: order[a:b]
        for k, a, b in zip(
            keys[starts].tolist(),
            starts.tolist(),
            np.r_[starts[1:], len(keys)].tolist(),
            strict=True,
        )
    }


def words(column):
    """Values as text to count; a date column without its time when every time in it is midnight."""
    if column.dtype.is_temporal():
        return column.dt.strftime(
            "%Y-%m-%d"
            if (column.dt.truncate("1d") == column).all()
            else "%Y-%m-%d %H:%M:%S"
        )
    return column.cast(pl.String)


def counts(column):
    """Each value with how many rows hold it, most first; ties in order of first appearance."""
    return (
        column.to_frame("v")
        .group_by("v", maintain_order=True)
        .len()
        .sort("len", descending=True, maintain_order=True)
        .rows()
    )


def value(v, most):
    if isinstance(v, date):
        return f"{v:%Y-%m-%d}"
    if isinstance(v, float):
        return f"{v:,.0f}" if v.is_integer() else f"{v:.4g}"
    text = " ".join(str(v).split())
    return text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + " […]"


def tasks(root, task):
    """The task's three tables one after another, with each row's split."""
    return pl.concat(
        [
            pl.read_parquet(Path(root) / "tasks" / task / f"{s}.parquet").with_columns(
                split=pl.lit(s)
            )
            for s in ("train", "val", "test")
        ]
    )


def sample(table, n=200):
    """`n` rows, the same rows pandas' DataFrame.sample(n, random_state=0) draws."""
    return table[np.random.RandomState(0).choice(table.height, n, replace=False)]


def labeller(path):
    """The RelBench task class `path` (module.Class) as a bare instance: its make_table reads only class attributes."""
    module, name = path.rsplit(".", 1)
    task = getattr(importlib.import_module(module), name)
    return task.__new__(task)


def label_tables(task, names):
    """Those of the tables `names` that `task`'s make_table reads its label from: named in its SQL, directly or by the
    variable it holds the table in."""
    source = inspect.getsource(type(task).make_table)
    found = re.search(r'duckdb\.sql\(\s*f?"""(.*?)"""', source, re.S)
    query = found.group(1) if found else source
    held = re.findall(
        r'(\w+)\s*=\s*db\.table_dict\[\s*["\'](\w+)["\']\s*\]\.df', source
    )  # (variable, table)
    named = lambda word: re.search(rf"\b{re.escape(word)}\b", query)  # noqa: E731
    return [
        name
        for name in names
        if named(name)
        or any(table == name and named(variable) for variable, table in held)
    ]


class Records:
    def __init__(self, root, task, splits=("train",)):
        root = Path(root)
        self.meta = yaml.safe_load((root / "manifest.yaml").read_text())["tables"]
        self.task = yaml.safe_load(
            (root / "tasks" / task / "manifest.yaml").read_text()
        )
        self.span = timedelta(
            days=int(self.task["timedelta"].split()[0])
        )  # RelBench writes "<n> days"
        self.pointing = [
            (name, column)
            for name, m in self.meta.items()
            for column, parent in m["fkeys"].items()
            if parent == self.task["entity_table"]
        ]
        self.labeller = labeller(self.task["label"])
        self.read = label_tables(
            self.labeller, list(self.meta)
        )  # the tables the label is read from
        labels = pl.concat(
            [pl.read_parquet(root / "tasks" / task / f"{s}.parquet") for s in splits]
        )
        labels = labels.select(
            _time=pl.col(self.task["time_col"]),
            _entity=pl.col(self.task["entity_col"]),
            _label=pl.col(self.task["target_col"]),
        )
        db = {
            name: pl.read_parquet(root / "db" / f"{name}.parquet").rechunk()
            for name in self.meta
        }
        self.hold(
            db, labels.with_columns(_known=pl.col("_time") + self.span)
        )  # a label is known once its window has closed

    def hold(self, db, labels):
        """Use the tables `db` and the labels `labels`, looked up once: each foreign key's rows by key, each table
        a key points at by its key, the entities' labels; how tables are shown is decided again for each time."""
        (
            self.db,
            self.labels,
            self.decided,
            self.shared,
            self.sorted,
            self.answered,
            self.latest_past,
            self.sql,
        ) = db, labels, {}, {}, {}, {}, {}, None
        self.index = {
            (name, column): lookup(db[name][column])
            for name, m in self.meta.items()
            for column in m["fkeys"]
        }
        pointed = {
            parent for m in self.meta.values() for parent in m["fkeys"].values()
        } | {self.task["entity_table"]}
        self.position = {
            name: dict(
                zip(
                    db[name][self.meta[name]["pkey"]].to_list(),
                    range(db[name].height),
                    strict=True,
                )
            )
            for name in pointed
        }
        linking = [
            (name, column)
            for name, column in self.pointing
            if len(self.meta[name]["fkeys"]) >= 2
        ]  # a link table has two or more keys
        self.keys = {
            (name, column): db[name][column].to_numpy() for name, column in linking
        }
        self.times = {
            name: db[name][self.meta[name]["time_col"]].to_numpy()
            for name, _ in linking
            if self.meta[name]["time_col"]
        }
        self.past = lookup(labels["_entity"])
        self.label_time, self.label_known, self.label = (
            labels[c].to_numpy() for c in ("_time", "_known", "_label")
        )

    def decide(self, when):
        """How each table is shown at `when`, decided from its rows dated before `when` (undated tables whole)."""
        if when in self.decided:
            return self.decided[when]
        db = {
            name: frame.filter(pl.col(self.meta[name]["time_col"]) < when)
            if self.meta[name]["time_col"]
            else frame
            for name, frame in self.db.items()
        }
        keys = {
            name: {m["pkey"], *m["fkeys"]} - {None} for name, m in self.meta.items()
        }
        columns = {
            name: [
                c
                for c in shown(db[name], keys[name], m["time_col"])
                if not (wordy(db[name][c]) and linked(db[name][c]))
            ]
            for name, m in self.meta.items()
        }  # links are left out
        columns[self.task["entity_table"]] = [
            c
            for c in columns[self.task["entity_table"]]
            if c != self.task["target_col"]
        ]
        text = {
            name: {
                c
                for c in cols
                if wordy(db[name][c])
                and (
                    db[name][c]
                    .drop_nulls()
                    .head(2000)
                    .cast(pl.String)
                    .str.len_chars()
                    .mean()
                    or 0
                )
                > 60
            }
            for name, cols in columns.items()
        }
        links = {
            name
            for name, m in self.meta.items()
            if len(m["fkeys"]) >= 2 and len(columns[name]) <= 1
        }
        # Integers with many values are codes, not quantities; digests are shown as how many rows share them.
        codes = {
            name: {
                c
                for c in cols
                if db[name][c].dtype.is_integer() and distinct(db[name][c]) > 1000
            }
            for name, cols in columns.items()
        }
        shared = set()
        for name, cols in columns.items():
            for c in [c for c in cols if wordy(db[name][c]) and hashed(db[name][c])]:
                if self.meta[name][
                    "time_col"
                ]:  # a count over every row of a dated table would include later rows
                    cols.remove(c)
                else:
                    shared.add((name, c))
                    if (name, c) not in self.shared:
                        self.shared[name, c] = dict(db[name][c].value_counts().rows())
        sparse = {
            name: {
                c
                for c in cols
                if "sparse" in RULES
                and db[name][c].dtype.is_numeric()
                and (db[name][c] == 0).sum() > db[name][c].count() / 2
            }
            for name, cols in columns.items()
        }  # numbers zero in most rows
        self.decided[when] = dict(
            columns=columns,
            text=text,
            links=links,
            codes=codes,
            digests=shared,
            sparse=sparse,
        )
        return self.decided[when]

    def at(self, table, keys):
        """The positions in `table` of the rows that `keys` point at; null for a key without a row."""
        position = self.position[table]
        return pl.Series([position.get(k) for k in keys.to_list()], dtype=pl.Int64)

    def earlier(self, key, when):
        """The entity's labels whose window closed before `when` (a window that ends on it reads rows dated that day), in table order."""
        rows = self.past.get(key, NONE)
        return rows[self.label_known[rows] < np.datetime64(when)]

    def evidence(self, key, when):
        name = self.task["entity_table"]
        time = self.meta[name]["time_col"]
        at = self.position[name].get(key)
        own = None if at is None else self.db[name].row(at, named=True)
        lines = [
            f"Prediction time: {when:%Y-%m-%d}. Rows dated before it are shown; 'd' is days before it.",
            "",
            f"## {name}: the entity",
        ]
        if own is None or time and (own[time] is None or own[time] >= when):
            lines[-1] += ": no row dated before the prediction time"
        else:
            lines += [
                f"{c}: {self.show(name, c, own[c], TEXT if c in self.text[name] else CELL)}"
                for c in self.columns[name]
                if own[c] is not None
                and str(own[c]).strip()
                and not self.zero(name, c, own[c])
            ]
        for table, column in self.pointing:
            lines += ["", *self.table(table, column, key, when)]
        if "grandchildren" in RULES:
            for table, column in self.pointing:
                lines += self.below(table, column, key, when)
        if "siblings" in RULES:
            lines += self.siblings(key, when)
        mine = self.earlier(key, when) if not RULES & {"past", "unlabelled"} else NONE
        if "past" in RULES:
            lines += self.asked(key, when)
        if len(mine):
            mine = mine[
                np.argsort(-self.label_time[mine].astype(np.int64), kind="stable")
            ]  # latest first
            lines += [
                "",
                f"## earlier labels of this {name} (latest first; {summary(self.label[mine])} of {len(mine)})",
                ", ".join(
                    f"{t}: {answer(y)}"
                    for t, y in zip(
                        np.datetime_as_string(self.label_time[mine[:20]], unit="D"),
                        self.label[mine[:20]],
                        strict=True,
                    )
                ),
            ]
        for table, column in self.pointing:
            found = (
                self.neighbours(table, column, key, when)
                if table in self.links and "unlabelled" not in RULES
                else []
            )
            lines += ["", *found] if found else []
        if "kin" in RULES:
            lines += self.kin(key, when)
        return "\n".join(lines)

    def show(self, table, c, v, most):
        if (table, c) in self.digests:
            return f"shared by {self.shared[table, c].get(v, 0):,} {table} rows"
        return value(v, most)

    def cells(self, row, owner, most):
        return " | ".join(
            f"{c}: {self.show(t, x, row[c], most)}"
            for c, (t, x) in owner.items()
            if row[c] is not None
            and str(row[c]).strip()
            and not self.zero(t, x, row[c])
        )

    def zero(self, table, column, v):
        """Whether `v` is a zero of a column that is mostly zero, which goes unwritten under "sparse"."""
        return (
            column in self.sparse[table]
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and v == 0
        )

    def dated(self, table, rows, when):
        """`rows` of `table` dated before `when`, newest first (table order on a tie); undated rows as they are."""
        time = self.meta[table]["time_col"]
        return (
            rows.filter(pl.col(time) < when).sort(
                time, descending=True, maintain_order=True
            )
            if time
            else rows
        )

    def rows(self, table, column, key, when):
        return self.dated(
            table, self.db[table][self.index[table, column].get(key, NONE)], when
        ), self.meta[table]["time_col"]

    def others(self, table, rows, key):
        """`rows` of `table` but those that point at the entity: it shows its own rows already."""
        for c, parent in self.meta[table]["fkeys"].items():
            if parent == self.task["entity_table"]:
                rows = rows.filter(pl.col(c).ne_missing(key))
        return rows

    def early(self, table, at, when):
        """Which of the rows of `table` at `at` are dated before `when`."""
        time = self.meta[table]["time_col"]
        return (
            (self.db[table][time].gather(at) < when).fill_null(False) if time else None
        )

    def inline(self, rows, owner, keys, parent, when, key, further):
        """`rows` with the columns of the `parent` rows that `keys` point at, null where that row is not dated before
        `when` (or, a step `further`, is the entity's own row); with grandparents, the rows those point at too. Also
        how the header names what was inlined."""
        at = self.at(parent, keys)
        keep = self.early(parent, at, when)
        if further and parent == self.task["entity_table"]:
            keep = (
                (keys.ne_missing(key)) if keep is None else keep & keys.ne_missing(key)
            )
        taken, names = (
            set(owner) | set(rows.columns),
            {},
        )  # a name already taken gets its table's
        for x in self.columns[parent]:
            name = f"{parent}.{x}" if x in taken else x
            while name in taken:
                name += "'"
            names[x] = name
            taken.add(name)
        if names:
            inlined = (
                self.db[parent].select(pl.col(list(names)).gather(at)).rename(names)
            )
            if (
                keep is not None
            ):  # a dated row is inlined only if dated before the prediction time
                inlined = inlined.select(pl.when(keep).then(pl.all()))
            rows = rows.hstack(inlined)
        owner |= {shown: (parent, x) for x, shown in names.items()}
        used = (
            bool(at.is_not_null().any())
            if keep is None
            else bool((at.is_not_null() & keep).any())
        )
        grand = []
        if not further and "grandparents" in RULES:
            for c, onward in self.meta[parent]["fkeys"].items():
                ahead = self.db[parent][c].gather(at)
                if keep is not None:  # nothing reached through a row that is not shown
                    ahead = pl.DataFrame({c: ahead}).select(
                        pl.when(keep).then(pl.col(c))
                    )[c]
                rows, owner, (_, reached) = self.inline(
                    rows, owner, ahead, onward, when, key, True
                )
                grand += [onward] if reached and self.columns[onward] else []
        return (
            rows,
            owner,
            (parent + (f" and their {', '.join(grand)}" if grand else ""), used),
        )

    def table(self, table, column, key, when):
        rows, _ = self.rows(table, column, key, when)
        apart = "focus" in RULES and rows.height > LISTED and table not in self.read
        return self.section(
            table, rows, column, f"## {table}", key, when, *((NEAR,) if apart else ())
        )

    def section(self, table, rows, skip, title, key, when, listed=LISTED, bare=False):
        """Rows of `table`, newest first, with what each points at (but through `skip`) inlined unless `bare`:
        summarized when there are more than `listed`, then the latest listed."""
        time = self.meta[table]["time_col"]
        owner = {
            c: (table, c) for c in self.columns[table]
        }  # each shown column, and the table and column it comes from
        plain = (
            "focus" in RULES and table not in self.read
        )  # not a table the label is read from
        via, groups = (
            [],
            [],
        )  # each inlined row's table, the column pointing at it, and its shown columns (its own parents' too)
        for c, parent in self.meta[table]["fkeys"].items():
            if c != skip and not bare:
                before = set(owner)
                rows, owner, (name, _) = self.inline(
                    rows, owner, rows[c], parent, when, key, False
                )
                via.append(name)
                groups.append((parent, c, [x for x in owner if x not in before]))
        via = f" (with {', '.join(via)})" if via else ""
        if rows.is_empty():
            return [f"{title}{via}: none"]
        lines, recent = (
            [f"{title}{via}: {rows.height:,} row{'s' if rows.height > 1 else ''}"],
            [],
        )
        if time:
            dated = rows[time]
            ago = (np.datetime64(when, "ns") - dated.to_numpy()) // np.timedelta64(
                1, "D"
            )
            if len(np.unique(ago)) == 1:
                lines[0] += f", all dated {dated[0]:%Y-%m-%d} ({ago[0]:,} d)"
            else:
                lines[0] += f", {ago.min():,} to {ago.max():,} d"
                spans = [
                    self.span * k
                    for k in (1, 4, 13, 52)
                    if self.span * k <= when - dated.min() + self.span
                ]
                lines.append(
                    "rows in the last "
                    + ", ".join(
                        f"{s.days:,} d: {int((ago <= s.days).sum()):,}" for s in spans
                    )
                )
                if (
                    "windows" in RULES and not plain
                ):  # the spans that hold some of the rows, not all
                    recent = [
                        (s.days, pl.Series(ago <= s.days))
                        for s in spans
                        if 0 < (ago <= s.days).sum() < rows.height
                    ]
                days = sorted(set(ago.tolist()))
                gaps = [b - a for a, b in zip(days, days[1:], strict=False)]
                if not bare:
                    lines.append(
                        f"days between dates with rows, latest first: {', '.join(map(str, gaps[:12]))}"
                        + (
                            f"; median of all {len(gaps)}: {float(statistics.median(gaps)):g}"
                            if len(gaps) > 12
                            else ""
                        )
                    )
        said = lambda some: {
            c: x
            for c, x in owner.items()
            if some[c][0] is not None
            and str(some[c][0]).strip()
            and not self.zero(*x, some[c][0])
            and some[c].n_unique() == 1
        }  # noqa: E731
        if (
            "once" in RULES and rows.height > 1 and (shared := said(rows))
        ):  # a value every row shares, once
            lines.append(
                f"in every row: {self.cells(rows.row(0, named=True), shared, CELL)}"
            )
            owner = {c: x for c, x in owner.items() if c not in shared}
        if rows.height > listed:  # summarize, then list the latest
            sparse = {}  # mostly-zero numbers: their non-zero means, one line a table
            for c in owner:
                kept = rows[c].drop_nulls()
                source, original = owner[c]
                if kept.is_empty() or original in self.text[source]:
                    continue
                if (
                    original in self.sparse[source]
                    and original not in self.codes[source]
                ):
                    if (mean := float(kept.mean())) != 0:
                        sparse.setdefault(source, []).append(f"{c} {value(mean, CELL)}")
                elif numeric(kept) and original not in self.codes[source]:
                    lines.append(
                        f"{c}: mean {value(float(kept.mean()), CELL)}, min {value(float(kept.min()), CELL)}, max {value(float(kept.max()), CELL)}"
                    )
                    means = [
                        (days, rows[c].filter(mask).mean())
                        for days, mask in recent
                        if source == table
                    ]  # the table's own numbers
                    if any(m is not None for _, m in means):
                        lines[-1] += "; mean in the last " + ", ".join(
                            f"{days:,} d: {value(float(m), CELL)}"
                            for days, m in means
                            if m is not None
                        )
                    if "series" in RULES and source == table and not plain:
                        lines[-1] += "; latest first: " + ", ".join(
                            "-" if v is None else value(v, CELL)
                            for v in rows[c].head(SERIES).to_list()
                        )
                else:
                    top = counts(words(kept))
                    repeated = (
                        [(v, n) for v, n in top if n > 1]
                        if owner[c] not in self.digests
                        else []
                    )  # values that occur once say nothing in a summary
                    lines.append(
                        f"{c}: {len(top):,} distinct"
                        + (
                            "; "
                            + ", ".join(
                                f"{value(v, 40)} ({n:,})" for v, n in repeated[:TOP]
                            )
                            if repeated
                            else ""
                        )
                    )
            lines += [
                f"{source} numbers mostly zero, mean over the rows (zero where not given): {', '.join(means)}"
                for source, means in sparse.items()
            ]
            lines.append(f"latest {listed}:")
        top, found = rows.head(listed), []
        if (
            "once" in RULES and 1 < top.height < rows.height and (shared := said(top))
        ):  # and one the listed rows share
            lines.append(
                f"in each row below: {self.cells(top.row(0, named=True), shared, CELL)}"
            )
            owner = {c: x for c, x in owner.items() if c not in shared}
        inlined = {x for _, _, names in groups for x in names}
        own = {c: x for c, x in owner.items() if c not in inlined}
        for row in top.iter_rows(named=True):
            stamp = ""
            if time and lines[0].find("all dated") < 0:
                stamp = (
                    f"{row[time]:%Y-%m-%d}"
                    + (f" ({(when - row[time]).days:,} d)" if "ages" in RULES else "")
                    + ": "
                )
            parts = [
                (
                    parent,
                    row[c],
                    self.cells(row, {x: owner[x] for x in names if x in owner}, CELL),
                )
                for parent, c, names in groups
            ]
            found.append(
                (
                    stamp,
                    self.cells(row, own, CELL),
                    tuple((parent, k, text) for parent, k, text in parts if text),
                )
            )
        same = lambda r: (r[0], r[1], tuple((parent, t) for parent, _, t in r[2]))  # noqa: E731
        found = [
            (next(group), 1 + sum(1 for _ in group))
            for _, group in itertools.groupby(found, same)
        ]  # identical rows once, with how many
        seen = {}  # each inlined row that several listed rows point at, to its number
        many = (
            {
                k
                for k, n in collections.Counter(
                    (parent, k) for (_, _, parts), _ in found for parent, k, _ in parts
                ).items()
                if n > 1
            }
            if "once" in RULES
            else set()
        )
        for (stamp, mine, parts), n in found:
            cells = [mine]
            for parent, k, text in parts:
                if (parent, k) not in many:
                    cells.append(text)
                elif (parent, k) in seen:
                    cells.append(f"{parent} {seen[parent, k]}")
                else:
                    seen[parent, k] = sum(t == parent for t, _ in seen) + 1
                    cells.append(f"{parent} {seen[parent, k]}: {text}")
            cells = " | ".join(c for c in cells if c)
            line = (
                f"- {stamp}{cells}"
                if cells or "once" not in RULES
                else f"- {stamp}".rstrip(": ")
            )
            lines.append(line + (f" (×{n})" if n > 1 else ""))
        return lines

    def below(self, table, column, key, when):
        """Grandchildren: for each table that points at `table`, its rows that point at the entity's rows of `table`
        dated before `when`, but not at the entity itself."""
        pkey, lines = self.meta[table]["pkey"], []
        ids = self.rows(table, column, key, when)[0][pkey].to_list() if pkey else []
        for name, m in self.meta.items():
            for c in [c for c, parent in m["fkeys"].items() if parent == table and ids]:
                at = np.sort(
                    np.concatenate([self.index[name, c].get(k, NONE) for k in ids])
                )  # table order
                found = self.others(
                    name, self.dated(name, self.db[name][at], when), key
                )
                if found.height:
                    lines += [
                        "",
                        *self.section(
                            name,
                            found,
                            c,
                            f"## {name} pointing at its {table}",
                            key,
                            when,
                        ),
                    ]
        return lines

    def siblings(self, key, when):
        """Siblings: for the latest row of each dated table that points at the entity, each other row it points at
        (dated before `when`), then for each table pointing at that row its other rows of the last WINDOW windows."""
        seen, lines, days = set(), [], (self.span * WINDOW).days
        for table, column in self.pointing:
            rows, time = self.rows(table, column, key, when)
            if not time or rows.is_empty():
                continue
            latest = rows.row(0, named=True)
            for c, parent in self.meta[table]["fkeys"].items():
                at, stamp = (
                    self.position[parent].get(latest[c]),
                    self.meta[parent]["time_col"],
                )
                if (
                    c == column
                    or at is None
                    or (parent, latest[c]) in seen
                    or parent == self.task["entity_table"]
                    and latest[c] == key
                ):
                    continue
                own = self.db[parent].row(at, named=True)
                if stamp and (
                    "lasting" in RULES or own[stamp] is None or own[stamp] >= when
                ):
                    continue
                seen.add((parent, latest[c]))
                name = next(
                    (
                        x
                        for x in self.columns[parent]
                        if wordy(self.db[parent][x]) and (parent, x) not in self.digests
                    ),
                    None,
                )
                label = (
                    ", ".join(
                        (
                            [value(own[name], 60)]
                            if name and own[name] is not None
                            else []
                        )
                        + ([f"{own[stamp]:%Y-%m-%d}"] if stamp else [])
                    )
                    or parent
                )
                for other, m in self.meta.items():
                    for s in [
                        s for s, target in m["fkeys"].items() if target == parent
                    ]:
                        found = self.others(
                            other, self.near(other, s, latest[c], when), key
                        )
                        if found.height:
                            window = f" in the last {days:,} d" if m["time_col"] else ""
                            title = f'## {other} of the {parent} row "{label}" (in its latest {table} row), other rows{window}'
                            lines += [
                                "",
                                *self.section(
                                    other,
                                    found,
                                    s,
                                    title,
                                    key,
                                    when,
                                    *((NEAR, True) if "lasting" in RULES else ()),
                                ),
                            ]
        return lines

    def near(self, table, column, value, when):
        """The rows of `table` whose `column` is `value`: if dated, those of the last WINDOW windows before `when`,
        newest first; at most the latest MANY."""
        time = self.meta[table]["time_col"]
        if not time:
            return self.db[table][self.index[table, column].get(value, NONE)[:MANY]]
        spans, times, at = self.ordered(table, column)
        a, b = spans.get(value, (0, 0))
        low, high = np.searchsorted(
            times[a:b],
            [np.datetime64(when - self.span * WINDOW, "ns"), np.datetime64(when, "ns")],
        )
        return self.dated(
            table, self.db[table][np.sort(at[a + low : a + high][-MANY:])], when
        )

    def ordered(self, table, column):
        """A dated table's rows by `column`, each value's in time order (table order on a tie), built once: each
        value's span, the times and the positions."""
        if (table, column) not in self.sorted:
            time = self.db[table][self.meta[table]["time_col"]].cast(pl.Datetime("ns"))
            found = (
                pl.DataFrame(
                    {
                        "key": self.db[table][column],
                        "time": time,
                        "at": np.arange(len(time)),
                    }
                )
                .drop_nulls()
                .sort("key", "time", maintain_order=True)
            )
            keys, spans = found["key"].to_numpy(), {}
            if len(keys):
                starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
                spans = dict(
                    zip(
                        keys[starts].tolist(),
                        zip(
                            starts.tolist(),
                            np.r_[starts[1:], len(keys)].tolist(),
                            strict=True,
                        ),
                        strict=True,
                    )
                )
            self.sorted[table, column] = (
                spans,
                found["time"].to_numpy(),
                found["at"].to_numpy(),
            )
        return self.sorted[table, column]

    def neighbours(self, table, column, key, when):
        """Labels known at `when` of other entities that share a linked row with this one."""
        other, parent = next(
            (c, p) for c, p in self.meta[table]["fkeys"].items() if c != column
        )
        links, time = self.rows(table, column, key, when)
        found = (
            links[other].drop_nulls().unique(maintain_order=True)
        )  # a link row can lack its other key
        at = self.at(parent, found)
        early = self.early(parent, at, when)
        if (
            early is not None
        ):  # a dated row counts only if dated before the prediction time
            found, at = found.filter(early), at.filter(early)
        if found.is_empty():
            return []
        name = self.columns[parent][0] if self.columns[parent] else None
        lines = [
            f"## labels known before the prediction time of other {self.task['entity_table']} sharing a {parent} row"
        ]
        groups = list(
            zip(
                self.db[parent][name].gather(at).to_list() if name else found.to_list(),
                ([p] for p in found.to_list()),
                strict=True,
            )
        )
        if len(groups) > LINKS:
            groups = [(f"any of its {len(groups):,} {parent} rows", found.to_list())]
        latest_map = self.latest_past_map(when) if "past" in RULES else None
        for label, ids in groups:
            linked = np.concatenate(
                [self.index[table, other].get(p, NONE) for p in ids]
            )
            if time:  # other entities are found only through link rows dated before the prediction time
                linked = linked[self.times[table][linked] < np.datetime64(when)]
            if latest_map is not None:
                uniq = (
                    np.unique(self.keys[table, column][linked]).tolist()
                    if len(linked)
                    else []
                )
                seen = [
                    latest_map[mate]
                    for mate in uniq
                    if mate != key and mate in latest_map
                ]
            else:
                mates = [
                    mate
                    for mate in dict.fromkeys(self.keys[table, column][linked].tolist())
                    if mate != key
                ]
                seen = [
                    found[0]
                    for found in (
                        self.label[self.earlier(mate, when)[-1:]] for mate in mates
                    )
                    if len(found)
                ]
            label = "(empty)" if label is None else value(label, 60)
            lines.append(
                f"- {label}: {len(seen):,} labelled, {summary(seen)}"
                if seen
                else f"- {label}: none labelled"
            )
        return lines

    def latest_past_map(self, when):
        """Cached {entity: latest_past_label} at `when` (equivalent to self.known(mate, when)[0][0])."""
        if when not in self.latest_past:
            rows, back, label = self.answers(when)
            self.latest_past[when] = {
                ent: label[at[int(np.argmin(back[at]))]].item()
                for ent, at in rows.items()
                if len(at)
            }
        return self.latest_past[when]

    def kin(self, key, when):
        """Labels known at `when` of the other entities whose rows of the last WINDOW windows point at an undated row
        that this entity's rows of those windows point at too, through any dated table that is not a link table."""
        entity, days = self.task["entity_table"], (self.span * WINDOW).days
        mates = {}  # each such row, (its table, its key), to the other entities, in the order met
        for table, column in self.pointing:
            for c, parent in self.meta[table]["fkeys"].items():
                if (
                    c == column
                    or parent == entity
                    or self.meta[parent]["time_col"]
                    or table in self.links
                    or not self.meta[table]["time_col"]
                ):
                    continue
                for p in (
                    self.near(table, column, key, when)[c]
                    .drop_nulls()
                    .unique(maintain_order=True)
                    .to_list()
                ):
                    others = (
                        self.near(table, c, p, when)[column]
                        .drop_nulls()
                        .unique(maintain_order=True)
                        .to_list()
                    )
                    mates.setdefault((parent, p), {}).update(
                        dict.fromkeys(m for m in others if m != key)
                    )
        lines = []
        for parent in dict.fromkeys(parent for parent, _ in mates):
            name = self.columns[parent][0] if self.columns[parent] else None
            groups = [
                (
                    value(
                        self.db[parent][name][self.position[parent][p]] if name else p,
                        60,
                    ),
                    list(found),
                )
                for (t, p), found in mates.items()
                if t == parent
            ]
            if len(groups) > LINKS:
                groups = [
                    (
                        f"any of its {len(groups):,} {parent} rows",
                        list(dict.fromkeys(m for _, found in groups for m in found)),
                    )
                ]
            lines += [
                "",
                f"## labels known before the prediction time of other {entity} with rows in the last {days:,} d pointing at the same {parent} row",
            ]
            for label, found in groups:
                known = [
                    (labels, back)
                    for labels, back in (self.known(mate, when) for mate in found)
                    if len(labels)
                ]
                if not known:
                    lines.append(f"- {label}: none labelled")
                    continue
                recent = np.concatenate(
                    [labels[back <= WINDOW] for labels, back in known]
                )
                lines.append(
                    f"- {label}: {len(known):,} labelled, {summary([labels[0] for labels, _ in known])} at their latest label"
                    + (
                        f"; {summary(recent)} of their {len(recent):,} labels in the last {days:,} d"
                        if len(recent)
                        else ""
                    )
                )
        return lines

    def answers(self, when):
        """The task's own label (its RelBench class's make_table) at each of the PAST windows before `when`, of the rows
        dated before `when` alone: every entity's rows of the answer (by entity), how many windows back each is, and its
        label."""
        if when not in self.answered:
            import duckdb
            import pandas as pd

            if self.sql is None:  # every table as a DuckDB relation, handed over once
                # make_table queries DuckDB's default connection, one per serialize worker: DuckDB's defaults (every
                # core, 80% of the host's memory) are per connection.
                duckdb.execute("SET threads = 1")
                duckdb.execute("SET memory_limit = '8GB'")
                self.sql = {
                    name: duckdb.arrow(self.db[name].to_arrow()) for name in self.meta
                }
            tables = {}
            for name, whole in self.sql.items():
                time = self.meta[name]["time_col"]
                tables[name] = SimpleNamespace(
                    df=whole.filter(f""""{time}" < TIMESTAMP '{when}'""")
                    if time
                    else whole
                )
            timestamps = pd.Series(
                [
                    pd.Timestamp(when) - k * pd.Timedelta(self.span)
                    for k in range(1, PAST + 1)
                ]
            )
            columns = [
                self.task["time_col"],
                self.task["entity_col"],
                self.task["target_col"],
            ]
            found = self.labeller.make_table(
                SimpleNamespace(table_dict=tables), timestamps
            ).df[columns]
            found = pl.from_pandas(found).drop_nulls()
            back = (
                np.datetime64(when, "us")
                - found[self.task["time_col"]].to_numpy().astype("datetime64[us]")
            ) / np.timedelta64(self.span)
            # A sum of decimals differs in its last bits with the order DuckDB adds the rows in; rounded, it reads the same.
            label = (
                found[self.task["target_col"]].to_numpy().astype(np.int64)
                if EDGES is None
                else found[self.task["target_col"]]
                .to_numpy()
                .astype(np.float64)
                .round(6)
            )
            self.answered[when] = (
                lookup(found[self.task["entity_col"]]),
                back.round().astype(np.int64),
                label,
            )
        return self.answered[when]

    def known(self, key, when):
        """The entity's labels known at `when`, latest first, and how many windows back each is: under "past" the
        database's answers for the earlier windows, else the label tables' whose window has closed."""
        if "past" in RULES:
            rows, back, label = self.answers(when)
            at = rows.get(key, NONE)
            at = at[np.argsort(back[at], kind="stable")]
            return label[at], back[at]
        at = self.earlier(key, when)
        at = at[np.argsort(-self.label_time[at].astype(np.int64), kind="stable")]
        return self.label[at], (
            np.datetime64(when) - self.label_time[at]
        ) / np.timedelta64(self.span)

    def asked(self, key, when):
        """The task's question for the entity at each of the PAST windows before `when`, latest first."""
        labels, back = self.known(key, when)
        said = dict(zip(back.tolist(), labels.tolist(), strict=True))
        title = (
            f"## the question asked at earlier times: the {PAST} windows of {self.span.days} d before the prediction time, latest first, "
            f"answered from the rows dated before it (- where it did not arise for this {self.task['entity_table']})"
        )
        if EDGES is not None:
            return [
                "",
                title,
                ", ".join(
                    answer(said[k]) if k in said else "-" for k in range(1, PAST + 1)
                ),
            ] + (
                [
                    f"{summary(list(said.values()))} over the {len(said)} windows where it arose"
                ]
                if said
                else []
            )
        return [
            "",
            title,
            ", ".join(
                {1: "yes", 0: "no"}.get(said.get(k), "-") for k in range(1, PAST + 1)
            ),
        ] + (
            [f"yes in {sum(said.values())} of the {len(said)} windows where it arose"]
            if said
            else []
        )

    def record(self, key, when):
        vars(self).update(
            self.decide(when)
        )  # columns, text, links, codes, digests and sparse numbers as shown at `when`
        criterion = f"{self.task['description']} The window is the {self.span.days} days after the prediction time."
        asked = f"Question: {criterion}\n\n" if "question" in RULES else ""
        return dict(
            prompt=asked + self.evidence(key, when),
            criterion=criterion,
            options=["Yes", "No"] if EDGES is None else ranges(EDGES),
        )


if __name__ == "__main__":
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    from relarena.models.kronecker.prompt import prompt_text, request

    # One record exactly as the model reads it (chat template, thinking off): the row of any split given by an
    # entity and a date, else the training row of a 200-row sample whose length is nearest the sample's median.
    root, task, *pick = sys.argv[1:]
    records = Records(root, task)
    e, t, y = (
        records.task["entity_col"],
        records.task["time_col"],
        records.task["target_col"],
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    text = lambda r: prompt_text(tokenizer, request(records.record(r[e], r[t])))  # noqa: E731
    table = tasks(root, task)
    drawn = list(sample(table).iter_rows(named=True))
    tokens = np.array([len(tokenizer(text(r))["input_ids"]) for r in drawn])
    if pick:
        row = table.filter(
            (pl.col(e).cast(pl.String) == pick[0])
            & (pl.col(t) == datetime.fromisoformat(pick[1]))
        ).row(0, named=True)
    else:
        train = [i for i, r in enumerate(drawn) if r["split"] == "train"]
        row = drawn[
            train[int(np.abs(tokens[train] - np.median(tokens[train])).argmin())]
        ]
    shown = text(row)
    print(shown)
    print(
        f"\nRECORD {row[e]}@{row[t]:%Y-%m-%d} | LABEL {y} = {row[y]} | TOKENS {len(tokenizer(shown)['input_ids']):,}"
    )
    print(
        f"tokens over 200 rows of all splits: median {int(np.median(tokens))}, 90% {int(np.quantile(tokens, 0.9))}, max {tokens.max()}"
    )
