"""Opt-in wall-clock measurements for in-process model fits and predictions."""

from __future__ import annotations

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
