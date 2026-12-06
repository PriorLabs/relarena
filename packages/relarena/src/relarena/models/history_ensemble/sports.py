"""Summarize Formula One race fields and event-network attendance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .history import (
    DAY,
    activity,
    category,
    divide,
    integers,
    numbers,
    seconds,
    static,
    take,
)


def f1(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Estimate driver form, teammate-relative pace and seasonal race frequency."""
    drivers = db["drivers"]
    r = db["results"]
    q = db["qualifying"]
    standings = db["standings"]
    wd = (180, 365, 730, 1460, 0)
    static(dest, drivers, ids, [], ["nationality"], ["code"])
    dest["age"] = (anchors - take(seconds(drivers.dob), ids)) / (DAY * 365.25)
    dest["id"] = ids
    dest["freeze_lag"] = (anchors - ends) / DAY
    race = integers(r.raceId)
    position = numbers(r.positionOrder)
    grid = numbers(r.grid)
    grid = np.where(grid > 0, grid, np.nan)
    dnf = numbers(r.statusId) != 1
    points = numbers(r.points)
    field_size = take(
        numbers(
            r.groupby("raceId").positionOrder.max().reindex(np.arange(len(db["races"])))
        ),
        race,
    )
    marks = {
        "finish": position,
        "grid": grid,
        "dnf": dnf,
        "points": points,
        "top3": grid <= 3,
        "podium": position <= 3,
        "gridpct": divide(grid, field_size),
        "finishpct": divide(position, field_size),
        "won": position == 1,
    }
    # Team strength and a driver-versus-teammate comparison are visible after each race.
    grouped = r.groupby(["raceId", "constructorId"], observed=True)
    for col, name in [("positionOrder", "finish"), ("grid", "grid")]:
        value = numbers(r[col])
        marks["team_" + name] = numbers(grouped[col].transform("mean"))
        marks["relative_" + name] = value - marks["team_" + name]
    result = activity(
        dest,
        "race",
        r,
        "driverId",
        "date",
        ids,
        ends,
        wd,
        marks,
        last=(1, 3, 7, 15),
        days=False,
    )
    team = result.lag(integers(r.constructorId)[result.tl.order])
    team = np.nan_to_num(team, nan=-1).astype("int64")
    activity(
        dest,
        "team",
        r,
        "constructorId",
        "date",
        team,
        ends,
        wd,
        {k: marks[k] for k in ("grid", "finish", "dnf", "top3", "points")},
        last=(1, 10),
    )
    qpos = numbers(q.position)
    activity(
        dest,
        "qual",
        q,
        "driverId",
        "date",
        ids,
        ends,
        wd,
        {"pos": qpos, "top3": qpos <= 3, "pole": qpos == 1},
        last=(1, 5),
    )
    activity(
        dest,
        "standing",
        standings,
        "driverId",
        "date",
        ids,
        ends,
        [365, 0],
        {k: standings[k] for k in ("position", "wins", "points")},
        last=(1,),
    )
    for k in (3, 8, 16, 32):
        lo = np.maximum(result.first, result.end - k)
        count = result.end - lo
        for name in ("grid", "finish", "dnf", "top3", "points"):
            x = np.nan_to_num(marks[name][result.tl.order], nan=0)
            cs = np.r_[0, np.cumsum(x, dtype=float)]
            dest[f"last{k}_{name}"] = divide(cs[result.end] - cs[lo], count)
    # Race frequency varies strongly through the year. Estimate it from prior seasons.
    races = db["races"]
    rt = seconds(races.date)
    found = []
    month = (
        anchors.astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12
    ) + 1
    dest["month"] = month
    dest["season_sin"] = np.sin(2 * np.pi * month / 12)
    dest["season_cos"] = np.cos(2 * np.pi * month / 12)
    horizon = int(task.timedelta.total_seconds())
    rts = np.sort(rt)
    for years in (1, 2, 3, 4, 5):
        origin = anchors - years * 365.25 * DAY
        available = origin + horizon <= ends
        n = np.searchsorted(rts, origin + horizon, "right") - np.searchsorted(
            rts, origin, "right"
        )
        found.append(np.where(available, n, np.nan))
    arr = np.array(found)
    dest["races_season"] = divide(np.nansum(arr, axis=0), np.isfinite(arr).sum(axis=0))


def event(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Describe observed attendance, invitations, social edges and host behavior."""
    users = db["users"]
    att = db["event_attendees"]
    ev = db["events"]
    social = db["user_friends"]
    inter = db["event_interest"]
    static(
        dest, users, ids, ["birthyear", "timezone"], ["locale", "gender", "location"]
    )
    dest["user_age"] = (ends - take(seconds(users.joinedAt), ids)) / DAY
    # Friend edges are timeless in RelBench's canonical state. Fix the vocabulary on
    # this state.
    for c in ("user", "friend"):
        count = (
            social[c]
            .value_counts(sort=False)
            .reindex(np.arange(len(users)), fill_value=0)
        )
        dest["degree_" + c] = take(count, ids)
    # Only attendees connected to users in the censored DB contribute to the user's
    # history.
    a = att.loc[att.user_id.notna(), ["event", "user_id", "status", "start_time"]].copy(
        deep=False
    )
    stat = a.status.to_numpy()
    when = a.start_time
    people = integers(a.user_id)
    eventid = integers(a.event)
    w = (3, 7, 14, 21, 28, 42, 63, 91, 0)
    yes = (stat == "yes") | (stat == "maybe")
    inv = stat == "invited"
    no = stat == "no"
    fields = {"attend": yes, "invited": inv, "no": no}
    # Event size includes anonymous attendees, all drawn from completed historical
    # events.
    sizes = (
        att.event.value_counts(sort=False)
        .reindex(np.arange(len(ev)), fill_value=0)
        .to_numpy()
    )
    fields["size"] = np.log1p(take(sizes, eventid))
    user_host = take(integers(ev.user_id), eventid, -1).astype("int64")
    fields["host_known"] = user_host >= 0
    uc = take(category(users.location), people)
    ec = take(category(ev.city), eventid)
    fields["city_known"] = np.isfinite(ec)
    fields["location_match"] = uc == ec
    v = activity(
        dest,
        "rsvp",
        a,
        "user_id",
        "start_time",
        ids,
        ends,
        w,
        fields,
        last=(1, 2, 5, 10, 20),
        days=True,
    )
    for name, signal in [
        ("yes", yes),
        ("invited", inv),
        ("no", no),
        ("maybe", stat == "maybe"),
    ]:
        sub = a.loc[signal]
        activity(
            dest,
            name,
            sub,
            "user_id",
            "start_time",
            ids,
            ends,
            w,
            last=(1, 2, 5),
            days=True,
        )
    activity(
        dest, "host", ev, "user_id", "start_time", ids, ends, [7, 28, 91, 0], last=(1,)
    )
    activity(
        dest,
        "interest",
        inter,
        "user",
        "timestamp",
        ids,
        ends,
        [7, 28, 0],
        {k: inter[k] for k in ("interested", "not_interested", "invited")},
        last=(1,),
    )
    # Individual preferences for event communities and repeated invitations over recent
    # weeks.
    for source_name, group in [
        ("host", user_host),
        ("city", np.nan_to_num(ec, nan=-1).astype("int64")),
    ]:
        groups = pd.DataFrame(
            {
                "person": people,
                "group": group,
                "t": when.to_numpy(),
                "yes": yes,
                "inv": inv,
            }
        )
        groups = groups[groups.group >= 0].sort_values(
            ["person", "group", "t"], kind="stable"
        )
        gp = groups.groupby(["person", "group"], sort=False)
        groups["prev"] = gp.cumcount()
        groups["prior_yes"] = gp.yes.cumsum() - groups.yes.astype(int)
        groups["prior_inv"] = gp.inv.cumsum() - groups.inv.astype(int)
        activity(
            dest,
            "repeat_" + source_name,
            groups,
            "person",
            "t",
            ids,
            ends,
            [7, 28, 0],
            {
                "prior": np.log1p(groups.prev),
                "prior_yes": np.log1p(groups.prior_yes),
                "prior_inv": np.log1p(groups.prior_inv),
            },
            last=(1,),
        )
    # Week-to-week bursts and weekly recurrence are different from steady volume.
    for lag in (1, 2, 3, 4, 6, 8):
        hist = v.tl.view(ids, ends - lag * 7 * DAY, [7])
        dest[f"lag_n{lag}"] = hist.counts[7]
        dest[f"lag_yes{lag}"] = hist.sums(yes[v.tl.order])[7]
        dest[f"lag_inv{lag}"] = hist.sums(inv[v.tl.order])[7]
