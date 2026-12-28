"""Generate the README leaderboard tables, joint plot and JSON from checked-in results.

The leaderboard web page fetches docs/leaderboards.json from main, so keep its path
and fields stable.

Each method's kind (model or system) comes from the results. Labels come from
registry aliases, so run it in the dev environment, which installs the TabPFN-Rel
plugin. Every method must be registered there or listed in EXTERNAL_METHODS.
"""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from relarena.evaluation import compute_leaderboard, display_name
from relarena_core.discovery import discover_models
from relarena_core.registry import registry

ROOT = Path(__file__).resolve().parents[1]
#: Methods ranked without registering in the dev environment, because their package
#: pins dependencies that conflict with it, mapped to their board label.
EXTERNAL_METHODS: dict[str, str] = {
    "rdblearn-2026-12-04": "rdblearn-latest",
    "relflow-2026-11-04": "relflow-2026-11-04",
    "relflow-2026-11-30": "relflow-latest",
}
START = "<!-- BEGIN GENERATED LEADERBOARDS -->"
END = "<!-- END GENERATED LEADERBOARDS -->"
MODEL_COLOR = "#557a95"
CONSTANT_COLOR = "#b8bdc4"
INK = "#303740"
PLOT_CAPTION = (
    "Entries marked as systems (hatched) comply "
    "with RelArena-α's data states and evaluation regime but not with its standardized "
    "tuning regime. Each panel reports slightly different Elo for the same method, "
    "since Elo ratings are relative."
)
CAPTION = (
    "**Models** (solid bars) use RelArena's standardized tuning regime. "
    "**Systems** (hatched bars) follow the same data states and evaluation protocol "
    "but bring their own tuning procedure. The left panel compares models; "
    "the right includes both models and systems. Each panel computes Elo separately, "
    "so the same method can have different ratings in the two panels. "
    "See [models and systems](docs/adding-a-model.md#model-or-system) "
    "for the submission contracts."
)


def draw_board(ax: Axes, board: pd.DataFrame, title: str) -> None:
    """Draw bars from the global-constant anchor with full bootstrap intervals."""
    # Hide only the plotted row; LightGBM still contributes to Elo and tables.
    board = board.loc[board.index != "lightgbm"]
    anchor = float(board.loc["constant-global", "elo"])
    for position, (method, row) in enumerate(board.iterrows()):
        system = row["kind"] == "system"
        color = (
            CONSTANT_COLOR
            if method in {"constant-global", "constant-per-entity"}
            else MODEL_COLOR
        )
        ax.barh(
            position,
            row["elo"] - anchor,
            left=anchor,
            height=0.62,
            color="white" if system else color,
            edgecolor=MODEL_COLOR if system else "none",
            hatch="///" if system else None,
            linewidth=1,
            zorder=2,
        )
        lower, upper = row["elo"] - row["elo-"], row["elo"] + row["elo+"]
        ax.hlines(position, lower, upper, color=INK, linewidth=1, zorder=3)
        ax.vlines(
            [lower, upper],
            position - 0.07,
            position + 0.07,
            color=INK,
            linewidth=1,
            zorder=3,
        )
        ax.text(
            upper + 18,
            position,
            f"{row['elo']:.1f}",
            va="center",
            fontsize=10,
            color=INK,
        )
    ax.set_yticks(range(len(board)), board.index)
    ax.invert_yaxis()
    ax.axvline(anchor, color="#9299a2", linewidth=0.8, zorder=1)
    ax.set_xlim(
        min(anchor, float((board["elo"] - board["elo-"]).min())) - 25,
        float((board["elo"] + board["elo+"]).max()) + 145,
    )
    ax.set_xlabel(f"Elo (anchored at {anchor:.0f})", labelpad=10)
    ax.set_title(title, fontsize=14, pad=15)
    ax.grid(axis="x", color="#d7dce1", linewidth=0.7, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9299a2")


def plot_boards(boards: list[tuple[str, pd.DataFrame]]) -> bytes:
    """Render leaderboard panels with a shared legend and standard fonts."""
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, axes = plt.subplots(
            1,
            len(boards),
            figsize=(
                7 * len(boards),
                0.40 * max((b.index != "lightgbm").sum() for _, b in boards) + 2.2,
            ),
            squeeze=False,
        )
        for ax, (title, board) in zip(axes[0], boards, strict=True):
            draw_board(ax, board, title)
        handles = [
            Patch(facecolor=MODEL_COLOR, label="Model"),
            Patch(facecolor=CONSTANT_COLOR, label="Constant predictor"),
        ]
        if any((b["kind"] == "system").any() for _, b in boards):
            handles.append(
                Patch(
                    facecolor="white",
                    edgecolor=MODEL_COLOR,
                    hatch="///",
                    label="System",
                )
            )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.10),
            ncol=3,
            frameon=False,
        )
        fig.text(
            0.5,
            0.065,
            fill(PLOT_CAPTION, width=125),
            ha="center",
            fontsize=9,
            color=INK,
        )
        fig.text(
            0.5,
            0.025,
            "Higher Elo is better · 95% bootstrap intervals",
            ha="center",
            fontsize=9,
            color=INK,
        )
        fig.tight_layout(rect=(0, 0.19, 1, 1), w_pad=3)
        buffer = BytesIO()
        fig.savefig(
            buffer, format="png", dpi=180, facecolor="white", bbox_inches="tight"
        )
        plt.close(fig)
        return buffer.getvalue()


def board_rows(board: pd.DataFrame) -> list[dict[str, object]]:
    """List a board's rows as shown in the tables, rounded to one decimal."""
    # Iterate the numeric columns only: a string column would turn the values into
    # Python floats, which round differently from numpy at .x5 ties.
    return [
        {
            "rank": position,
            "method": method,
            "kind": board.loc[method, "kind"],
            "elo": round(row["elo"], 1),
            "lower": round(row["elo"] - row["elo-"], 1),
            "upper": round(row["elo"] + row["elo+"], 1),
        }
        for position, (method, row) in enumerate(
            board.drop(columns="kind").iterrows(), start=1
        )
    ]


def build_board(results: pd.DataFrame, kinds: frozenset[str] | None) -> pd.DataFrame:
    """Rank the methods of the given kinds by Elo, with their kind and display label."""
    if kinds is not None:
        results = results[results["kind"].isin(kinds)]
    board = compute_leaderboard(results).sort_values(
        "elo", ascending=False, kind="stable"
    )
    board["kind"] = board.index.map(dict(zip(results["model"], results["kind"])))
    return board.rename(index=lambda m: EXTERNAL_METHODS.get(m) or display_name(m))


def render_board(rows: list[dict[str, object]], title: str) -> str:
    """Render a collapsible Markdown leaderboard table."""
    lines = [
        "<details>",
        f"<summary><b>{title} leaderboard table</b></summary>",
        "",
        "| Rank | Method | Kind | Elo | 95% bootstrap interval |",
        "|---:|---|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank']} | {row['method']} | {str(row['kind']).capitalize()} "
            f"| {row['elo']:.1f} | {row['lower']:.1f}–{row['upper']:.1f} |"
        )
    lines.extend(["", "</details>"])
    return "\n".join(lines)


def main() -> int:
    """Update generated content, or check that it matches the source results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if generated content is stale"
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    results = pd.read_csv(ROOT / "baseline_results/results.csv")
    discover_models()
    kind = results.drop_duplicates(["model", "kind"]).set_index("model")["kind"]
    if bad := sorted(
        kind.index[kind.index.duplicated() | ~kind.isin(["model", "system"])]
    ):
        parser.error(
            f"results need one kind, model or system, per method: {', '.join(bad)}"
        )
    if unknown := sorted(
        m for m in kind.index if m not in registry and m not in EXTERNAL_METHODS
    ):
        parser.error(f"results name unregistered methods: {', '.join(unknown)}")
    if wrong := sorted(
        m for m, k in kind.items() if m in registry and registry.kind(m) != k
    ):
        parser.error(f"results kind differs from the registry: {', '.join(wrong)}")
    sections = [
        "![Models and models + systems: Elo ratings with 95% bootstrap intervals](docs/leaderboards.png)",
        CAPTION,
    ]
    boards = []
    outputs: dict[Path, bytes] = {}
    for title, kinds in (
        ("Models", frozenset({"model"})),
        ("Models + systems", None),
    ):
        board = build_board(results, kinds)
        boards.append((title, board))
        sections.append(render_board(board_rows(board), title))
    outputs[ROOT / "docs/leaderboards.png"] = plot_boards(boards)
    data = {
        "databases": results["dataset"].nunique(),
        "tasks": len(results[["dataset", "task"]].drop_duplicates()),
        "seeds": sorted(results["seed"].unique().tolist()),
        "boards": [{"title": t, "rows": board_rows(b)} for t, b in boards],
    }
    outputs[ROOT / "docs/leaderboards.json"] = (
        json.dumps(data, indent=2) + "\n"
    ).encode()
    readme = ROOT / "README.md"
    before, rest = readme.read_text().split(START)
    _, after = rest.split(END)
    outputs[readme] = (
        before + START + "\n\n" + "\n\n".join(sections) + "\n\n" + END + after
    ).encode()
    stale = []
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_bytes() != content:
                stale.append(path)
        else:
            path.write_bytes(content)
            print(path)
    if stale:
        for path in stale:
            print(f"Stale leaderboard content: {path}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
