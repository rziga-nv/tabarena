"""Compare default TabArena models' fit, predict and combined times on official splits.

Run as python -m scripts.compare_tabarena_timings from the repository root.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext
from tabarena.models._registry import get_model_registry
from tabarena.models._timing import ModelTimingMixin, collect_forward_timings

STAGES = ("Fit", "Predict", "Fit + predict")
DEFAULT_DATASET = "airfoil_self_noise"
DEFAULT_MODELS = ("Kumo-Tabular-Medium-v2", "Causilo-1.5")
MODEL_ALIASES = {
    "kumomedium": "Kumo-Tabular-Medium",
    "kumomediumv2": "Kumo-Tabular-Medium-v2",
    "causilov15": "Causilo-1.5",
}


@dataclass(frozen=True)
class Timing:
    total: float
    forward: float | None

    def cells(self) -> tuple[str, str, str]:
        if self.forward is None or self.total <= 0:
            return f"{self.total:.3f}", "n/a", "n/a"
        other = self.total - self.forward
        return (
            f"{self.total:.3f}",
            f"{self.forward:.3f} ({self.forward / self.total:.1%})",
            f"{other:.3f} ({other / self.total:.1%})",
        )


def resolve_models(values, registry) -> tuple[str, ...]:
    def normalize(name):
        return "".join(char for char in name.casefold() if char.isalnum())

    by_name = {normalize(name): name for name in registry}
    names = []
    for value in values:
        normalized = normalize(value)
        name = value if value in registry else MODEL_ALIASES.get(normalized, by_name.get(normalized))
        if name not in registry:
            raise ValueError(f"Unknown model {value!r}. Use --list-models for registered names.")
        names.append(name)
    return tuple(dict.fromkeys(names))


def benchmark_pair(context, experiment, dataset, split, output_dir, *, user_tasks=None) -> dict[str, Timing]:
    jobs = context.build_jobs([experiment], task_subset=TaskSubset(dataset_names=[dataset], split_indices=[split]))
    with collect_forward_timings() as forwards:
        results = context.run_jobs(
            jobs, expname=output_dir, register=False, cache_mode="ignore", debug_mode=True, user_tasks=user_tasks
        )
    if len(results) != 1:
        raise RuntimeError(f"Expected one result for {dataset}/{experiment.name}, got {len(results)}.")

    (result,) = results
    totals = {"Fit": result["time_train_s"], "Predict": result["time_infer_s"]}
    measured = {}
    for stage, total in totals.items():
        forward = forwards.get(stage)
        if forward is None or not 0 < forward <= total:
            raise RuntimeError(f"{dataset}/{experiment.name} · {stage}: invalid or missing forward timing ({forward}).")
        measured[stage] = Timing(total, forward)
    fit, predict = measured.values()
    combined = fit.forward + predict.forward if fit.forward is not None and predict.forward is not None else None
    measured["Fit + predict"] = Timing(fit.total + predict.total, combined)
    return measured


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=(
            "Defaults to Kumo Medium v2 and Causilo 1.5 on Airfoil. Select models that implement ModelTimingMixin."
        ),
    )
    parser.add_argument("--models", "--model", action="extend", nargs="+", help="Registered models. Repeatable.")
    parser.add_argument("--datasets", "--dataset", action="extend", nargs="+", help="TabArena datasets. Repeatable.")
    parser.add_argument("--split", default="r0f0", help="Official outer split. Defaults to %(default)s.")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/tabarena_timing_comparison"))
    parser.add_argument(
        "--list-models", action="store_true", help="List models with dedicated forward timing and exit."
    )
    parser.add_argument("--list-datasets", action="store_true", help="List dataset names and exit.")
    args = parser.parse_args()

    registry = get_model_registry()
    if args.list_models:
        print(
            *sorted(name for name, info in registry.items() if issubclass(info.model_cls, ModelTimingMixin)), sep="\n"
        )
        return
    context = TabArenaContext()
    metadata = context.task_metadata_collection.task_metadata_by_dataset()
    if args.list_datasets:
        print(*sorted(metadata), sep="\n")
        return
    try:
        models = resolve_models(args.models or DEFAULT_MODELS, registry)
    except ValueError as exc:
        parser.error(str(exc))
    datasets = tuple(dict.fromkeys(args.datasets or [DEFAULT_DATASET]))
    for dataset in datasets:
        if dataset not in metadata:
            parser.error(f"Unknown dataset {dataset!r}. Use --list-datasets for dataset names.")
        if args.split not in metadata[dataset].splits_metadata:
            parser.error(f"Dataset {dataset!r} has no split {args.split!r}.")

    for model in models:
        if not issubclass(registry[model].model_cls, ModelTimingMixin):
            parser.error(f"{model} does not implement ModelTimingMixin. Use --list-models for supported models.")

    experiments = {}
    for name in models:
        bundle = TabArenaV0pt1ExperimentBundle(models=[(name, 0)], sequential_local_fold_fitting=True)
        (experiments[name],) = bundle.build_experiments(num_gpus=int(registry[name].method_metadata.compute == "gpu"))

    columns = ["Dataset", "Stage", *(f"{name} {kind}" for name in models for kind in ("total", "forward", "other"))]
    rows = []
    failures = []
    for dataset in datasets:
        results = {}
        for name in models:
            try:
                results[name] = benchmark_pair(context, experiments[name], dataset, args.split, args.output_dir)
            except Exception as exc:
                failures.append(f"{dataset}/{name}: {type(exc).__name__}: {exc}")
                print(failures[-1], file=sys.stderr, flush=True)
        size = metadata[dataset]
        label = f"{dataset} ({size.num_instances:,.0f} × {size.num_features:,})"
        for stage in STAGES:
            rows.append(
                [
                    label if stage == "Fit" else "",
                    stage,
                    *(
                        cell
                        for name in models
                        for cell in (results[name][stage].cells() if name in results else ("n/a",) * 3)
                    ),
                ]
            )

    table = pd.DataFrame(rows, columns=columns)
    csv_path = args.output_dir / "timings.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    print(f"\nTabArena {args.split} · seconds · dataset size = rows × input columns")
    print(table.to_string(index=False))
    print(f"\nCSV saved to {csv_path.resolve()}")
    if failures:
        raise SystemExit(f"{len(failures)} benchmark pair(s) failed. See the errors above.")


if __name__ == "__main__":
    main()
