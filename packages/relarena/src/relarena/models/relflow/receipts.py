"""Observe both official fit and prediction calls without changing their inputs."""

import hashlib
import json
import math
import os
from pathlib import Path


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str))
    tmp.replace(path)


def before(model, task, train, validation, seed):
    phase = model.run_identity.phase
    base = Path(os.environ["REPRO_OUTPUT"])
    out = base / phase
    out.mkdir(exist_ok=True)
    os.environ["LAB_OUTPUT_DIR"] = str(out)
    expected = json.loads((base / "expected.json").read_bytes())
    assert model.config == expected["config"] and seed == expected["seed"]
    assert os.environ["PYTHONHASHSEED"] == str(seed)
    write(out / "fit-seed.json", {"seed": seed, "pythonhashseed": os.environ["PYTHONHASHSEED"]})
    assert phase in ("inner", "outer")
    assert (validation is None) == (phase == "outer")
    assert len(train) == expected[phase + "_rows"], (phase, len(train), expected)
    write(base / "progress.json", {"phase": "preparing", "split": phase, "rows": len(train)})


def after_fit(model, train):
    trainer = model.fitted.model.trainer
    loader = trainer.train_dataloader
    facts = {"rows": len(train), "steps": int(trainer.global_step), "batch": model.fitted.batch_size,
             "workers": loader.num_workers, "persistent_workers": loader.persistent_workers,
             "history_rows": len(model.fitted.history.labels), "precision": model.fitted.precision,
             "accelerator": model.fitted.accelerator, "config": model.config}
    assert facts["batch"] == 32 and facts["workers"] == 0 and not facts["persistent_workers"]
    assert facts["steps"] == math.ceil(len(train) / 32) * model.config["recipe"]["passes"]
    assert facts["history_rows"] == facts["rows"] and facts["accelerator"] == "gpu"
    write(Path(os.environ["LAB_OUTPUT_DIR"]) / "fit.json", facts)


def after_predict(model, task, table, predictions):
    import numpy as np
    import torch

    out = Path(os.environ["LAB_OUTPUT_DIR"])
    values = np.asarray(predictions, dtype=np.float64)
    has_target = task.target_col in table.df
    assert model.run_identity.phase != "outer" or not has_target
    assert values.shape == (len(table),) and np.isfinite(values).all()
    np.save(out / "predictions.npy", values, allow_pickle=False)
    table.df[[task.entity_col, task.time_col]].to_parquet(out / "anchors.parquet", index=False)
    weights = hashlib.sha256()
    for name, tensor in sorted(model.fitted.model.state_dict().items()):
        if isinstance(tensor, torch.Tensor):
            weights.update(name.encode())
            weights.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            weights.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    write(out / "prediction.json", {"rows": len(values), "weights_sha256": weights.hexdigest(),
          "predictions_sha256": file_digest(out / "predictions.npy"),
          "schema_sha256": file_digest(out / "model.yaml"), "target_in_eval_table": has_target})


def enabled():
    return bool(os.environ.get("REPRO_OUTPUT"))
