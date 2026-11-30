"""Persist the actual V5 model schema and live optimizer steps in the job output."""

import json
import os
import shutil
import time
from pathlib import Path

import lightning.pytorch as lit
import yaml

from .receipts import file_digest, write


def crossing(model):
    """Verify the SDK's coordinate mixer at every resolved branch."""
    if str(model.version) == "0.5.2":
        from relflow.architecture.encoder import RotaryTransformerEncoderLayer

        for path in model.schema.branches:
            mixer = model.nodes[str(path)].encoder.coordinate_encoder
            if mixer is not None and not isinstance(mixer, RotaryTransformerEncoderLayer):
                raise ValueError(f"Unexpected mixer in the pinned legacy SDK at {path}")
        return {"root_cross": False, "branch_cross": False, "cross_modules": []}
    from relflow.architecture.encoder import Cross

    flags = {}
    modules = []
    for address, branch in model.schema.branches.items():
        path = str(address)
        encoder = model.nodes[path].encoder
        slots = len(encoder.coordinate_origins) + sum(encoder.coordinate_branches.values())
        active = isinstance(encoder.coordinate_encoder, Cross)
        if active != (branch.cross and slots > 1):
            raise ValueError(f"Unexpected coordinate mixer at {path} with cross={branch.cross} and {slots} slots")
        flags[path] = branch.cross
        if active:
            modules.append(path)
    nested = {v for k, v in flags.items() if k != "/"}
    if len(nested) > 1:
        raise ValueError("The shared non-root crossing setting differs across branches")
    return {"root_cross": flags["/"], "branch_cross": next(iter(nested), False),
            "cross_modules": sorted(modules)}


def check_mean(schema, history):
    import math
    import pyarrow.parquet as pq
    fields = yaml.safe_load(schema.read_text())["fields"]
    if not history.outcome_mean or fields[history.outcome_mean]["type"] != "number":
        raise ValueError("Schema V6 requires a numeric entity outcome mean")
    batch = next(pq.ParquetFile(schema.parent / "train.parquet").iter_batches(
        columns=[history.history, history.outcome_mean], batch_size=64))
    observed = batch.to_pylist()
    nonempty = 0
    for row in observed:
        past = row[history.history]
        actual = row[history.outcome_mean]
        if past:
            nonempty += 1
            expected = math.fsum(item["value"] for item in past) / len(past)
            if actual is None or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("V6 outcome mean differs from its available outcome list")
        elif actual is not None:
            raise ValueError("An empty outcome history requires a null mean")
    return dict(rows=len(observed), with_history=nonempty)


class Progress(lit.Callback):
    def __init__(self, schema, history, model, batch, steps, split, recipe):
        self.output = Path(os.environ["LAB_OUTPUT_DIR"])
        self.progress = Path(os.environ.get("LAB_PROGRESS", self.output / "progress.json"))
        self.last = 0
        document = yaml.safe_load(schema.read_text())
        fields = document["fields"]
        branch = fields[history.history]
        age = branch["fields"]["age"]
        if (branch["length"] is not None or age["type"] != "duration"
            or age["query"] != ["known_at", "../as_of"] or fields[history.elapsed]["type"] != "duration"):
            raise ValueError("Fitted schema lost the uncapped prior outcomes or their duration")
        kind = fields["target"]["type"]
        if history.schema_version not in (6, 7) or kind != branch["fields"]["value"]["type"]:
            raise ValueError("V5 target and prior outcomes must share their native scalar type")
        if history.hurdle and (kind not in {"ordinal", "number"} or history.hurdle.kind != kind
                               or history.hurdle.cuts is not None or history.hurdle.amounts):
            raise ValueError("V5 zero hurdles require native positive magnitudes")
        import numpy as np
        labels = history.labels["value"].to_numpy()
        eligible = (kind in {"ordinal", "number"} and np.all(labels >= 0)
                    and np.any(labels > 0) and np.count_nonzero(labels == 0) >= 0.05 * len(labels))
        active = bool(eligible and recipe[kind + "_hurdle"])
        if active != (history.hurdle is not None):
            raise ValueError("Fitted hurdle disagrees with the inferred type, labels or selected switch")
        shutil.copyfile(schema, self.output / "model.yaml")
        def leaves(children):
            for child in children.values():
                if child["type"] == "branch":
                    yield from leaves(child["fields"])
                else:
                    yield child
        text = [field for field in leaves(fields) if field["type"] == "text"]
        assert fields['target'].get('predict') is True and not any('mask' in f for f in leaves(fields))
        assert all(f['encoder_rms'] is True and f['max_length'] == 128 for f in text)
        self.facts = dict(target_predict=True, text_fields=len(text), rms_text_fields=len(text),
            **crossing(model),
            schema_version=history.schema_version, adapter=f"relflow-v{history.schema_version}", outcome_mean=history.outcome_mean,
            outcome_mean_check=check_mean(schema, history), schema_revision=os.environ["ARENA_SCHEMA_REVISION"], schema_sha256=file_digest(schema),
            task=os.environ["ARENA_TASK"], request_id=os.environ["ARENA_REQUEST_ID"],
            plan_id=os.environ["ARENA_PLAN_ID"], job_id=os.environ["LAB_JOB_ID"],
            split=split, fit_history_cutoff=str(history.validation), prediction_history_cutoff=str(history.boundary), fit_rows=len(history.labels),
            target_type=fields["target"]["type"], hurdle=history.hurdle is not None,
            zero_decision_threshold=0.5 if history.hurdle else None,
            ordinal_hurdle=recipe["ordinal_hurdle"], number_hurdle=recipe["number_hurdle"], hurdle_eligible=bool(eligible),
            positive_bins=len(history.hurdle.amounts) if history.hurdle else 0,
            history_path=history.history, history_length=branch["length"], age=age["query"],
            history_value_type=branch["fields"]["value"]["type"], duration_granularity=age["granularity"],
            event_paths=len(history.events), peer_paths=len(history.cohorts), batch_size=batch,
            optimizer_steps=steps, relflow_version=str(model.version),
        )
        if history.schema_version == 7:
            from relflow import Index

            self.facts["indexes"] = {
                str(node.address): {"query": node.query, "granularity": node.granularity}
                for branch in model.schema.branches.values()
                for node in branch.fields
                if isinstance(node, Index)
            }
            if not any(item["query"] == "known_at" for item in self.facts["indexes"].values()):
                raise ValueError("Schema V7 requires the maturity clock on prior outcomes.")
        write(self.output / f"schema-v{history.schema_version}.json", self.facts)
        write(self.progress, dict(self.facts, phase="schema_ready", at=time.time(), optimizer_step=0))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        now = time.time()
        step = int(trainer.global_step)
        if step == 1 or now - self.last >= 10:
            self.last = now
            write(self.progress, dict(self.facts, phase="training", at=now, optimizer_step=step))

    def finish(self, metrics):
        write(self.output / "optimizer.json", metrics)
        write(self.progress, dict(self.facts, phase="prediction", at=time.time(), optimizer_step=metrics["optimizer_steps"]))
