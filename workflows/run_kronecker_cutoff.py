"""Run a historical Kronecker backbone on one RelArena task.

Run manually with the kronecker extra on a CUDA GPU. Pass the backbone,
dataset and task as positional arguments. Output is one JSON record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from relarena.models.kronecker.pit import KroneckerPIT, KroneckerPITEager
from relarena.models.kronecker.relic import KroneckerRelic
from relarena.runner import run_system_experiment

BACKBONES = {
    "pit": KroneckerPIT,
    "pit-eager": KroneckerPITEager,
    "relic": KroneckerRelic,
}


def main() -> None:
    """Evaluate one backbone and optionally save the ordered predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=BACKBONES)
    parser.add_argument("dataset")
    parser.add_argument("task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    system = BACKBONES[args.backbone]
    summary = run_system_experiment(
        system,
        args.dataset,
        args.task,
        seed=args.seed,
        cache_predictions=args.predictions is not None,
    )
    result = summary.result
    if args.predictions is not None:
        np.save(args.predictions, result.test_pred, allow_pickle=False)
    print(
        json.dumps(
            dict(
                system=system.name,
                revision=system.backbone[1],
                dataset=args.dataset,
                task=args.task,
                seed=args.seed,
                metric=summary.metric_name,
                test_score=result.test_score,
                time_total=result.time_total,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
