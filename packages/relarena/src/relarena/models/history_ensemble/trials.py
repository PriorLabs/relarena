"""Extract trial design and already reported study outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .history import (
    DAY,
    Timeline,
    activity,
    category,
    divide,
    integers,
    numbers,
    seconds,
    static,
    take,
)


def study_attributes(db: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Encode prospective trial characteristics from the censored clinical registry."""
    studies = db["studies"]
    study = studies.copy(deep=False)
    n = len(studies)
    idx = np.arange(n)
    attr = pd.DataFrame(index=idx)
    for c in ("enrollment", "number_of_arms", "number_of_groups"):
        attr[c] = study[c].values
    for c in (
        "source",
        "source_class",
        "phase",
        "study_type",
        "enrollment_type",
        "has_dmc",
        "is_fda_regulated_drug",
        "is_fda_regulated_device",
        "baseline_type_units_analyzed",
        "plan_to_share_ipd",
        "biospec_retention",
    ):
        attr["cat_" + c] = category(study[c])
        attr[c + "_known"] = study[c].notna().astype(float).values
    for c in (
        "brief_title",
        "official_title",
        "brief_summaries",
        "detailed_descriptions",
        "acronym",
        "baseline_population",
    ):
        attr[c + "_len"] = study[c].str.len().values
    title = study.brief_title.fillna("").str.lower()
    desc = title + " " + study.brief_summaries.fillna("").str.lower()
    keywords = [
        "random",
        "placebo",
        "controlled",
        "double.blind",
        "open.label",
        "single.arm",
        "dose",
        "safety",
        "efficacy",
        "healthy",
        "cancer",
        "tumor",
        "carcinoma",
        "diabet",
        "pediatric",
        "children",
        "elderly",
        "heart",
        "cardiac",
        "surgery",
        "vaccine",
        "chemotherap",
        "phase i",
        "phase ii",
        "phase iii",
        "pilot",
        "feasibility",
        "metastatic",
        "advanced",
        "refractory",
        "prevention",
        "non.inferior",
        "versus",
        "pharmacokinetic",
        "infection",
        "covid",
        "combination",
        "behavior",
        "blood pressure",
        "quality of life",
        "survival",
        "postoperative",
        "exercise",
        "hiv",
        "asthma",
        "depression",
        "renal",
        "breast",
        "leukemia",
        "lymphoma",
        "lung",
        "prostate",
        "hepatitis",
        "arthritis",
        "pain",
        "dose.escalation",
        "first.in.human",
        "immune",
        "stroke",
        "multiple sclerosis",
        "opioid",
        "obesity",
        "alzheimer",
    ]
    keys = {
        f"term_{w}": desc.str.contains(w, regex=True).astype("float32").values
        for w in keywords
    }
    attr = pd.concat([attr, pd.DataFrame(keys, index=idx)], axis=1)
    for table in ("designs", "eligibilities"):
        tab = db[table].drop_duplicates("nct_id").set_index("nct_id").reindex(idx)
        for c in tab:
            if c in ("id", "date", "nct_id"):
                continue
            if c in (
                "criteria",
                "masking_description",
                "population",
                "gender_description",
            ):
                attr[c + "_len"] = tab[c].str.len().values
            elif c in ("minimum_age", "maximum_age"):
                attr[c] = pd.to_numeric(
                    tab[c].str.extract(r"(\d+)", expand=False), errors="coerce"
                ).values
            else:
                attr["cat_" + c] = category(tab[c])
    for name, key in [
        ("conditions", "condition_id"),
        ("interventions", "intervention_id"),
        ("sponsors", "sponsor_id"),
        ("facilities", "facility_id"),
    ]:
        link = db[name + "_studies"].groupby("nct_id")[key]
        attr[name + "_n"] = link.count().reindex(idx, fill_value=0).values
        attr["cat_" + name + "_first"] = (
            link.first().reindex(idx).to_numpy(dtype=float, na_value=np.nan)
        )
    return attr.astype("float32")


def known_results(db: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute study and site outcome definitions from published primary analyses."""
    oa = db["outcome_analyses"]
    oc = db["outcomes"]
    primary = oc.outcome_type.eq("Primary").to_numpy()
    ok = (
        (take(primary, integers(oa.outcome_id), 0) == 1)
        & oa.p_value.between(0, 1)
        & ~oa.p_value_modifier.eq(">")
    )
    detail = oa.loc[ok, ["nct_id", "date", "p_value"]].copy()
    detail["study_success"] = detail.p_value.le(0.05)
    detail["site_success"] = detail.p_value.lt(0.05)
    return detail.groupby(["nct_id", "date"], as_index=False, observed=True).agg(
        study_success=("study_success", "max"),
        site_success=("site_success", "min"),
        n_analysis=("p_value", "count"),
    )


def trial(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Build clinical-study or site activity measured through the prediction origin."""
    studies = db["studies"]
    f = db["facilities"]
    links = db["facilities_studies"]
    attr = study_attributes(db)
    known = known_results(db)
    start = seconds(studies.start_date)
    n = len(studies)
    wd = (365, 1095, 2920, 0)
    if task.entity_table == "studies":
        for col in attr:
            dest[col] = take(attr[col], ids)
        dest["duration"] = (anchors - take(start, ids)) / DAY
        # All final reports for a study share its end date. Borrow rates only from OTHER
        # completed studies.
        for name, k in [
            ("conditions", "condition_id"),
            ("interventions", "intervention_id"),
            ("sponsors", "sponsor_id"),
            ("facilities", "facility_id"),
        ]:
            link = db[name + "_studies"]
            first = (
                link.drop_duplicates("nct_id")
                .set_index("nct_id")[k]
                .reindex(np.arange(n))
            )
            q = take(first.to_numpy(dtype=float, na_value=-1), ids, -1).astype("int64")
            prior = link[["nct_id", k]].merge(known, on="nct_id", how="inner")
            if len(prior):
                activity(
                    dest,
                    "prior_" + name,
                    prior,
                    k,
                    "date",
                    q,
                    ends,
                    wd,
                    {"success": prior.study_success, "site": prior.site_success},
                    last=(1,),
                )
        sa = db["reported_event_totals"]
        sa = (
            sa[sa.event_type.isin(["serious", "deaths"])]
            .groupby(["nct_id", "date"], as_index=False)
            .subjects_affected.sum()
        )
        for col in ("source", "phase"):
            codes, _ = pd.factorize(studies[col], sort=False)
            historical = take(codes, integers(sa.nct_id), -1).astype("int64")
            q = take(codes, ids, -1).astype("int64")
            en = take(numbers(studies.enrollment), integers(sa.nct_id))
            ratio = divide(numbers(sa.subjects_affected), en + 1)
            Tl = Timeline(historical, sa.date)
            Tl.view(q, ends, [1095, 0]).features(
                dest,
                "adverse_" + col,
                {
                    "rate": np.log1p(ratio),
                    "affected": np.log1p(numbers(sa.subjects_affected)),
                },
                last=(1,),
            )
    else:
        static(dest, f, ids, [], ["country", "city", "state", "name"], ["name", "zip"])
        completed = links[["nct_id", "facility_id"]].merge(
            known, on="nct_id", how="inner"
        )
        activity(
            dest,
            "site_report",
            completed,
            "facility_id",
            "date",
            ids,
            ends,
            wd,
            {"success": completed.site_success, "anysuccess": completed.study_success},
            last=(1, 2, 4, 8),
        )
        si = integers(links.nct_id)
        activity(
            dest,
            "site_study",
            links,
            "facility_id",
            "date",
            ids,
            ends,
            wd,
            {
                "enroll": np.log1p(take(numbers(studies.enrollment), si)),
                "size": np.log1p(take(attr.facilities_n, si)),
                "ca": take(attr.term_cancer, si),
            },
            last=(1,),
        )
        # For each independently requested site's historical cutoff, summarize its own
        # active trials.
        report_dates = (
            pd.concat(
                [
                    db[name][["nct_id", "date"]]
                    for name in (
                        "outcomes",
                        "reported_event_totals",
                        "drop_withdrawals",
                        "outcome_analyses",
                    )
                ]
            )
            .groupby("nct_id")
            .date.min()
            .reindex(np.arange(n))
        )
        finish = seconds(report_dates)
        finish = np.where(report_dates.isna(), np.iinfo("int64").max, finish)
        siteids = integers(links.facility_id)
        active_values = {
            c: np.full(len(ids), np.nan, dtype="float32")
            for c in [
                "active_n",
                "recent_n",
                "age",
                "sites",
                "enroll",
                "cancer",
                "ind",
                "phase3",
                "recent_sites",
                "latest_age",
            ]
        }
        for end in np.unique(ends):
            at = ends == end
            alive = (start[si] <= end) & (finish[si] > end) & (siteids >= 0) & (si >= 0)
            ids_s = si[alive]
            ages = (end - start[ids_s]) / DAY
            cols = {
                "age": ages,
                "sites": np.log1p(take(attr.facilities_n, ids_s)),
                "enroll": np.log1p(take(attr.enrollment, ids_s)),
                "cancer": take(attr.term_cancer, ids_s),
                "ind": studies.source_class.iloc[ids_s].eq("INDUSTRY").to_numpy(float),
                "phase3": studies.phase.iloc[ids_s]
                .astype(str)
                .str.contains("3")
                .to_numpy(float),
            }
            df = pd.DataFrame(dict(sid=siteids[alive], **cols))
            grp = df.groupby("sid", sort=False)
            avg = grp.mean()
            avg["active_n"] = grp.size()
            avg["latest_age"] = grp.age.min()
            new = df[df.age < 1460].groupby("sid")
            avg["recent_n"] = new.size()
            avg["recent_sites"] = new.sites.mean()
            vals = avg.reindex(ids[at])
            for k, arr in active_values.items():
                arr[at] = vals[k].to_numpy(dtype="float32")
        dest.update(active_values)
