"""Benchmark original Kumo Medium and Causilo 1.5 on a grid or a list of random-noise tasks.

Run as python -m scripts.benchmark_tabarena_size_grid from the repository root.
"""

from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scripts.compare_tabarena_timings import benchmark_pair

from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.benchmark.task import UserTask
from tabarena.benchmark.task.metadata import TaskMetadataCollection
from tabarena.contexts import TABARENA_V0PT1_VALIDATION_PROTOCOL, AbstractArenaContext

MODELS = {"kumo": "Kumo-Tabular-Medium", "causilo": "Causilo-1.5"}
STAGE_NAMES = {"Fit": "fit", "Predict": "predict", "Fit + predict": "combined"}
DEFAULT_ROWS = (500, 1_500, 5_000)
DEFAULT_COLUMNS = (5, 50, 200)


def make_task(rows: int, columns: int, seed: int, cache_dir: Path, *, classes: int | None = None):
    """Create Gaussian features and independent targets with a shared split seed across widths."""
    rng = np.random.default_rng([seed, rows, columns])
    frame = pd.DataFrame(
        rng.standard_normal((rows, columns), dtype=np.float32), columns=[f"feature_{i}" for i in range(columns)]
    )
    indices = np.random.default_rng([seed, rows]).permutation(rows)
    n_train = 2 * rows // 3
    splits = {0: {0: (indices[:n_train].tolist(), indices[n_train:].tolist())}}
    task_name = f"noise_{rows}x{columns}_seed{seed}"
    if classes is None:
        problem_type = "regression"
        frame["target"] = rng.standard_normal(rows, dtype=np.float32)
    else:
        problem_type = "classification"
        task_name += f"_{classes}classes"
        # Keep classes balanced within each split, then shuffle labels independently of features.
        labels = np.concatenate((np.arange(n_train) % classes, np.arange(rows - n_train) % classes))
        rng.shuffle(labels[:n_train])
        rng.shuffle(labels[n_train:])
        frame["target"] = pd.Categorical(labels[np.argsort(indices)])

    task = UserTask(task_name=task_name, task_cache_path=cache_dir)
    wrapper = task.create_task(dataset=frame, target_feature="target", problem_type=problem_type, splits=splits)
    task.save_task(wrapper)
    return task, wrapper.metadata


def plot_heatmaps(table: pd.DataFrame, path: Path, *, task_label: str, scatter: bool = False) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from matplotlib.ticker import PercentFormatter

    panels = (
        ("kumo_other_ratio", "Kumo Medium · outside forward", False),
        ("causilo_other_ratio", "Causilo 1.5 · outside forward", False),
        ("kumo_total_speedup", "Kumo speedup · total time", True),
        ("kumo_forward_speedup", "Kumo speedup · forward time", True),
    )
    speeds = table[["kumo_total_speedup", "kumo_forward_speedup"]].to_numpy(dtype=float)
    valid = speeds[np.isfinite(speeds) & (speeds > 0)]
    extent = max(1.0, float(np.abs(np.log2(valid)).max())) if valid.size else 1.0
    speed_norm = TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent)
    share_norm = Normalize(vmin=0, vmax=1)
    speed_ticks = np.arange(-int(extent), int(extent) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle(f"TabArena runtime by synthetic dataset size\nFit + predict · {task_label}", fontsize=15)
    for ax, (metric, title, is_speed) in zip(axes.flat, panels, strict=True):
        norm = speed_norm if is_speed else share_norm
        cmap = plt.colormaps["RdBu" if is_speed else "YlGnBu"].with_extremes(bad="#e4e7eb")
        if scatter:
            values = table[metric].to_numpy(dtype=float)
            colors = np.log2(values) if is_speed else values
            image = ax.scatter(
                table["features"], table["rows"], c=colors, cmap=cmap, norm=norm, s=85, plotnonfinite=True
            )
            ax.set(xscale="log", yscale="log")
        else:
            grid = table.pivot(index="rows", columns="features", values=metric).sort_index().sort_index(axis=1)
            values = grid.to_numpy(dtype=float)
            colors = np.log2(values) if is_speed else values
            image = ax.imshow(colors, cmap=cmap, norm=norm, origin="lower", aspect="auto", interpolation="nearest")
            ax.set_xticks(range(len(grid.columns)), labels=[f"{n:,}" for n in grid.columns])
            ax.set_yticks(range(len(grid.index)), labels=[f"{n:,}" for n in grid.index])
        ax.set_title(title)
        ax.set_xlabel("Input features")
        ax.set_ylabel("Total rows")

        colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
        if is_speed:
            colorbar.set_ticks(speed_ticks, labels=[f"{2.0**tick:g}×" for tick in speed_ticks])
            colorbar.set_label("Causilo time / Kumo time")
        else:
            colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            colorbar.set_label("Share of total time")

        if scatter:
            continue
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            if np.isfinite(value):
                red, green, blue, _ = cmap(norm(colors[row, column]))
                color = "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5 else "#14202c"
                label = f"{value:.2f}×" if is_speed else f"{value:.1%}"
            else:
                color, label = "#14202c", "n/a"
            ax.text(column, row, label, ha="center", va="center", color=color, fontweight="bold")

    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rows", nargs="+", type=int, help=f"Total row counts for the grid. Defaults to {DEFAULT_ROWS}."
    )
    parser.add_argument(
        "--columns", nargs="+", type=int, help=f"Feature counts for the grid. Defaults to {DEFAULT_COLUMNS}."
    )
    parser.add_argument("--classes", type=int, help="Generate classification tasks with this many classes in the grid.")
    parser.add_argument(
        "--points-csv", type=Path, help="Ordered CSV with rows, features, and classes (blank for regression)."
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed. Defaults to %(default)s.")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/tabarena_noise_size_grid"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a nonnegative seed.")
    if args.points_csv:
        if args.rows or args.columns or args.classes is not None:
            parser.error("Choose either --points-csv or the grid options --rows, --columns, and --classes.")
        columns = {"rows": int, "features": int, "classes": "Int64"}
        points = pd.read_csv(args.points_csv, usecols=list(columns), dtype=columns)[list(columns)]
        sizes = [
            (rows, features, None if pd.isna(classes) else int(classes))
            for rows, features, classes in points.itertuples(index=False, name=None)
        ]
    else:
        sizes = [
            (r, c, args.classes)
            for r, c in product(sorted(set(args.rows or DEFAULT_ROWS)), sorted(set(args.columns or DEFAULT_COLUMNS)))
        ]
    if not sizes or len(sizes) != len(set(sizes)):
        parser.error("Provide at least one shape, with each shape listed once.")
    for rows, features, classes in sizes:
        if features < 1 or (classes is not None and classes < 2) or 2 * rows // 3 < 8 * (classes or 1):
            parser.error("Each shape needs at least one feature and eight training rows, or eight rows per class.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    measurements_path = args.output_dir / "grid_timings.csv"
    experiments = TabArenaV0pt1ExperimentBundle(
        models=[(model, 0) for model in MODELS.values()], sequential_local_fold_fitting=True
    ).build_experiments(num_gpus=1)
    model_experiments = list(zip(MODELS, experiments, strict=True))

    records = []
    failures = []
    for cell, (rows, columns, classes) in enumerate(sizes, 1):
        task_type = "regression" if classes is None else "classification"
        label = task_type if classes is None else f"{task_type}, {classes} classes"
        print(f"\nPoint {cell}/{len(sizes)} · {rows:,} rows × {columns:,} input features · {label}", flush=True)
        task, metadata = make_task(rows, columns, args.seed, args.output_dir / "tasks", classes=classes)
        context = AbstractArenaContext(
            methods=[],
            task_metadata=TaskMetadataCollection.from_source([metadata]),
            validation_protocol=TABARENA_V0PT1_VALIDATION_PROTOCOL,
        )
        split = metadata.splits_metadata["r0f0"]
        record = {
            "task_type": task_type,
            "classes": classes,
            "rows": rows,
            "features": columns,
            "train_rows": split.num_instances_train,
            "test_rows": split.num_instances_test,
            "seed": args.seed,
        }
        # Alternate execution order with size while keeping both models on the same GPU.
        order = model_experiments if cell % 2 else reversed(model_experiments)
        for model, experiment in order:
            try:
                timings = benchmark_pair(
                    context, experiment, metadata.tabarena_task_name, "r0f0", args.output_dir / "raw", user_tasks=[task]
                )
            except Exception as exc:
                failure = f"{rows:,} × {columns:,} / {MODELS[model]}: {type(exc).__name__}: {exc}"
                failures.append(failure)
                print(failure, file=sys.stderr, flush=True)
                continue

            for stage, timing in timings.items():
                prefix = f"{model}_{STAGE_NAMES[stage]}"
                record[f"{prefix}_total_s"] = timing.total
                record[f"{prefix}_forward_s"] = timing.forward
                record[f"{prefix}_other_s"] = timing.total - timing.forward
            combined = timings["Fit + predict"]
            record[f"{model}_other_ratio"] = (combined.total - combined.forward) / combined.total
            print(f"{MODELS[model]} · {combined.total:.3f} s total · {combined.forward:.3f} s forward", flush=True)

        for metric in ("total", "forward"):
            record[f"kumo_{metric}_speedup"] = record.get(f"causilo_combined_{metric}_s", np.nan) / record.get(
                f"kumo_combined_{metric}_s", np.nan
            )
        for model in MODELS:
            record.setdefault(f"{model}_other_ratio", np.nan)
        records.append(record)
        table = pd.DataFrame(records)
        table.to_csv(measurements_path, index=False)

    if args.points_csv:
        for task_type, group in table.groupby("task_type", sort=False):
            plot_heatmaps(
                group,
                args.output_dir / f"{task_type}_measurements.png",
                task_label=task_type.capitalize(),
                scatter=True,
            )
    else:
        task_label = "Regression" if args.classes is None else f"Classification ({args.classes} classes)"
        plot_heatmaps(table, args.output_dir / "heatmaps.png", task_label=task_label)
    print(f"\nTimings saved to {measurements_path.resolve()}")
    if failures:
        raise SystemExit(f"{len(failures)} benchmark run(s) failed. See the errors above.")


if __name__ == "__main__":
    main()
