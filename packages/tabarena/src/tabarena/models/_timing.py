"""Opt-in wall-clock measurements for in-process model fits and predictions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter
from typing import TypedDict


class ModelTiming(TypedDict):
    model: str
    operation: str
    rows: int
    wall_s: float
    phases: dict[str, float]


_records: ContextVar[list[ModelTiming] | None] = ContextVar("model_timing_records", default=None)
_phases: ContextVar[dict[str, float] | None] = ContextVar("model_timing_phases", default=None)
_benchmark_stage: ContextVar[str | None] = ContextVar("benchmark_stage", default=None)
_forward_times: ContextVar[dict[str, float] | None] = ContextVar("benchmark_forward_times", default=None)


@contextmanager
def benchmark_stage(stage: str):
    """Identify the active TabArena wall timer for an in-process profiler."""
    token = _benchmark_stage.set(stage)
    try:
        yield
    finally:
        _benchmark_stage.reset(token)


@contextmanager
def collect_forward_timings():
    """Collect model-owned forward timings by the active TabArena wall timer."""
    totals = {}
    token = _forward_times.set(totals)
    try:
        yield totals
    finally:
        _forward_times.reset(token)


class ModelTimingMixin(ABC):
    """Opt-in interface for models that can isolate their neural forward calls."""

    @abstractmethod
    def _model_forward_timing(self):
        """Return a context manager that times this model's native forward calls."""

    def _forward_timing_enabled(self) -> bool:
        return model_timing_enabled() or (_forward_times.get() is not None and _benchmark_stage.get() is not None)

    def _record_forward_time(self, phase: str, seconds: float) -> None:
        record_model_phase(phase, seconds)
        record_model_phase("model_forward", seconds)
        totals = _forward_times.get()
        stage = _benchmark_stage.get()
        if totals is not None and stage is not None:
            totals[stage] = totals.get(stage, 0.0) + seconds


@contextmanager
def collect_model_timings():
    """Collect model timings in the current process without attaching them to fitted models."""
    records = []
    token = _records.set(records)
    try:
        yield records
    finally:
        _records.reset(token)


@contextmanager
def time_model_call(model: str, operation: str, rows: int):
    records = _records.get()
    if records is None:
        yield
        return
    phases = {}
    token = _phases.set(phases)
    start = perf_counter()
    try:
        yield
        records.append(
            {"model": model, "operation": operation, "rows": rows, "wall_s": perf_counter() - start, "phases": phases}
        )
    finally:
        _phases.reset(token)


def timed_model_call(operation: str):
    """Record one wrapper method call and its nested phases when collection is active."""

    def decorate(method):
        @wraps(method)
        def measured(self, X, *args, **kwargs):
            if _records.get() is None:
                return method(self, X, *args, **kwargs)
            with time_model_call(self.ag_name, operation, len(X)):
                return method(self, X, *args, **kwargs)

        return measured

    return decorate


def model_timing_enabled() -> bool:
    return _phases.get() is not None


def record_model_phase(name: str, seconds: float) -> None:
    phases = _phases.get()
    if phases is not None:
        phases[name] = phases.get(name, 0.0) + seconds


@contextmanager
def time_model_phase(name: str):
    if not model_timing_enabled():
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        record_model_phase(name, perf_counter() - start)
