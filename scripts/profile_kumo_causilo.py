"""Collect wall-clock timings from the model wrappers on TabArena Airfoil r0f0.

Run from the repository root with python -m scripts.profile_kumo_causilo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from scripts.run_kumo_causilo import DEFAULT_RESULTS, MODELS, run_benchmark

from tabarena.models._timing import collect_model_timings

DEFAULT_OUTPUT = DEFAULT_RESULTS.with_name("airfoil_kumo_causilo_model_timings")
# Select actual fold, refit, and test calls by size to exclude the synthetic warm-up.
STAGES = (
    ("Fold fitting", "fit", (876, 877), 8),
    ("Validation prediction", "predict", (125, 126), 8),
    ("Final refit", "fit", (1002,), 1),
    ("Test prediction", "predict", (501,), 1),
)


def summarize(runs: list[dict]) -> dict:
    summary = {}
    for stage, operation, sizes, expected_calls in STAGES:
        breakdowns = []
        for run in runs:
            calls = [call for call in run["calls"] if call["operation"] == operation and call["rows"] in sizes]
            if len(calls) != expected_calls:
                raise RuntimeError(f"{stage}: expected {expected_calls} model calls, found {len(calls)}.")
            totals = {"wrapper_total": sum(call["wall_s"] for call in calls)}
            for call in calls:
                for phase, seconds in call["phases"].items():
                    totals[phase] = totals.get(phase, 0.0) + seconds
            breakdowns.append(totals)
        phases = dict.fromkeys(phase for breakdown in breakdowns for phase in breakdown)
        summary[stage] = {phase: median(breakdown.get(phase, 0.0) for breakdown in breakdowns) for phase in phases}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, help="Measure one model. Defaults to all three.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Defaults to %(default)s.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed runs per model. Defaults to 3.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    models = (args.model,) if args.model else MODELS
    runs = {model: [] for model in models}
    for repeat in range(args.repeats):
        order = models if repeat % 2 == 0 else models[::-1]
        with collect_model_timings() as calls:
            results = run_benchmark(order, args.output_dir / f"run_{repeat + 1}")
        for model in models:
            ag_name = f"TA-{model}"
            (result,) = (result for result in results if result["framework"].startswith(f"{ag_name}_"))
            runs[model].append(
                {
                    "tabarena_fit_s": result["time_train_s"],
                    "tabarena_validation_s": result["method_metadata"]["info"]["predict_time"],
                    "tabarena_test_s": result["time_infer_s"],
                    "rmse": result["metric_error"],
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
    report_path = args.output_dir / "model_timings.json"
    report_path.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"\nModel timings saved to {report_path.resolve()}")


if __name__ == "__main__":
    main()
