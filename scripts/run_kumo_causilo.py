"""Run Kumo Medium, its v2 wrapper, and Causilo 1.5 on a TabArena r0f0 split."""

from __future__ import annotations

import argparse
from pathlib import Path

from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext

MODELS = ("Kumo-Tabular-Medium", "Kumo-Tabular-Medium-v2", "Causilo-1.5")
DEFAULT_DATASET = "airfoil_self_noise"
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "airfoil_kumo_causilo"


def run_benchmark(models: tuple[str, ...], results_dir: Path, *, dataset: str = DEFAULT_DATASET) -> list[dict]:
    """Fit the requested registry models on the same official outer split."""
    experiments = TabArenaV0pt1ExperimentBundle(models=[(model, 0) for model in models]).build_experiments(num_gpus=1)
    results = TabArenaContext().build_and_run_jobs(
        experiments,
        task_subset=TaskSubset(dataset_names=[dataset], split_indices=["r0f0"]),
        expname=results_dir,
        register=False,
        cache_mode="ignore",
    )
    if len(results) != len(models):
        raise RuntimeError(f"Expected {len(models)} {dataset} results, got {len(results)}.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="Run one model. Defaults to all three.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS, help="Defaults to %(default)s.")
    args = parser.parse_args()

    models = (args.model,) if args.model else MODELS
    results = run_benchmark(models, args.results_dir)

    print("\nAirfoil r0f0 · TabArena's recorded wall times")
    print(f"{'Method':<42} {'Fit (s)':>8} {'Validation (s)':>14} {'Test (s)':>9} {'RMSE':>8}")
    for result in results:
        validation_s = result["method_metadata"]["info"]["predict_time"]
        print(
            f"{result['framework']:<42} {result['time_train_s']:>8.3f} "
            f"{validation_s:>14.3f} {result['time_infer_s']:>9.3f} {result['metric_error']:>8.4f}"
        )
    print(f"Results saved under {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
