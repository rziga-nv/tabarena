"""Collect wall-clock timings from the model wrappers on a TabArena r0f0 split.

Run from the repository root with python -m scripts.profile_kumo_causilo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.benchmark.task.metadata import TaskSubset
from tabarena.contexts import TabArenaContext
from tabarena.models._timing import collect_model_timings

MODELS = ("Kumo-Tabular-Medium", "Kumo-Tabular-Medium-v2", "Causilo-1.5")
DEFAULT_DATASET = "airfoil_self_noise"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "experiments" / "airfoil_kumo_causilo_model_timings"


def run_benchmark(models: tuple[str, ...], results_dir: Path, *, dataset: str) -> list[dict]:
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


def stage_calls(calls: list[dict]) -> dict[str, list[dict]]:
    """Recover the eight official child fits from the call order, allowing batched queries."""
    fit_indices = [i for i, call in enumerate(calls) if call["operation"] == "fit"]
    if len(fit_indices) < 9:
        raise RuntimeError(f"Expected eight child fits and a refit, found {len(fit_indices)} fit calls.")
    *folds, refit = fit_indices[-9:]
    validation = []
    for start, stop in zip(folds, [*folds[1:], refit], strict=True):
        predictions = calls[start + 1 : stop]
        if not predictions or any(call["operation"] != "predict" for call in predictions):
            raise RuntimeError("Expected at least one validation prediction per fold.")
        validation.extend(predictions)
    if sum(call["rows"] for call in validation) != calls[refit]["rows"]:
        raise RuntimeError("Validation calls must cover the full training split exactly once.")
    if not calls[refit + 1 :]:
        raise RuntimeError("No test predictions followed the refit.")
    return {
        "Fold fitting": [calls[i] for i in folds],
        "Validation prediction": validation,
        "Final refit": [calls[refit]],
        "Test prediction": calls[refit + 1 :],
    }


def summarize(runs: list[dict]) -> dict:
    by_stage = {}
    for run in runs:
        for stage, calls in stage_calls(run["calls"]).items():
            totals = {"wrapper_total": sum(call["wall_s"] for call in calls)}
            for call in calls:
                for phase, seconds in call["phases"].items():
                    totals[phase] = totals.get(phase, 0.0) + seconds
            forward = totals.get("model_forward", 0.0)
            if stage in ("Validation prediction", "Test prediction") and forward <= 0:
                raise RuntimeError(f"No forward timing was recorded for {stage.lower()}.")
            totals["forward"] = forward
            totals["outside_forward"] = totals["wrapper_total"] - forward
            if stage == "Test prediction":
                totals["tabarena_total"] = run["tabarena_test_s"]
                totals["tabarena_outside_forward"] = totals["tabarena_total"] - forward
            by_stage.setdefault(stage, []).append(totals)
    summary = {}
    for stage, breakdowns in by_stage.items():
        phases = dict.fromkeys(phase for breakdown in breakdowns for phase in breakdown)
        summary[stage] = {phase: median(breakdown.get(phase, 0.0) for breakdown in breakdowns) for phase in phases}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", choices=MODELS, action="append", help="Repeat to select models. Defaults to all three."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="TabArena dataset name. Defaults to %(default)s.")
    parser.add_argument("--output-dir", type=Path, help="Override the dataset-specific experiment output directory.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed runs per model. Defaults to 3.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    models = tuple(dict.fromkeys(args.model)) if args.model else MODELS
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            DEFAULT_OUTPUT
            if args.dataset == DEFAULT_DATASET
            else DEFAULT_OUTPUT.with_name(f"{args.dataset}_kumo_causilo_model_timings")
        )
    runs = {model: [] for model in models}
    for repeat in range(args.repeats):
        order = models if repeat % 2 == 0 else models[::-1]
        with collect_model_timings() as calls:
            results = run_benchmark(order, output_dir / f"run_{repeat + 1}", dataset=args.dataset)
        for model in models:
            ag_name = f"TA-{model}"
            (result,) = (result for result in results if result["framework"].startswith(f"{ag_name}_"))
            runs[model].append(
                {
                    "tabarena_fit_s": result["time_train_s"],
                    "tabarena_validation_s": result["method_metadata"]["info"]["predict_time"],
                    "tabarena_test_s": result["time_infer_s"],
                    "metric_error": result["metric_error"],
                    "calls": [call for call in calls if call["model"] == ag_name],
                }
            )

    summary = {model: summarize(model_runs) for model, model_runs in runs.items()}
    for model, stages in summary.items():
        print(f"\n{model} · median wall seconds over {args.repeats} run(s)")
        for stage, phases in stages.items():
            print(f"  {stage:<32} {phases['wrapper_total']:>7.3f} s")
            for phase, seconds in phases.items():
                if phase != "wrapper_total":
                    print(f"    {phase:<39} {seconds:>7.3f} s")
    report_path = output_dir / "model_timings.json"
    report = {"dataset": args.dataset, "summary": summary, "runs": runs}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nModel timings saved to {report_path.resolve()}")


if __name__ == "__main__":
    main()
