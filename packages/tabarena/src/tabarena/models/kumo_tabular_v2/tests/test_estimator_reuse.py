from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_uncached_estimator_is_reused_and_rebuilt_after_load(tmp_path, monkeypatch):
    pytest.importorskip("sdm")

    from tabarena.models.kumo_tabular_v2 import _estimators
    from tabarena.models.kumo_tabular_v2.model import KumoTabularMediumV2Model

    build_estimator = _estimators.build_estimator
    build_count = 0

    def count_builds(*args, **kwargs):
        nonlocal build_count
        build_count += 1
        return build_estimator(*args, **kwargs)

    monkeypatch.setattr(_estimators, "build_estimator", count_builds)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 5)), columns=list("abcde"))
    y = pd.Series(X["a"] + X["b"])
    model = KumoTabularMediumV2Model(
        path=str(tmp_path),
        name="kumo",
        problem_type="regression",
        eval_metric="rmse",
        hyperparameters={"num_estimators": 1, "cache_context": False},
    )
    model.fit(X=X.iloc[:80], y=y.iloc[:80], num_gpus=0)
    assert build_count == 1
    query = X.iloc[80:]
    expected = model.predict_proba(query)
    assert build_count == 1
    path = Path(model.save())
    sizes_with_estimator = {file.name: file.stat().st_size for file in path.glob("model*")}

    model.reduce_memory_size(remove_fit=True)
    assert model._uncached_estimator is None
    model.save()
    assert {file.name: file.stat().st_size for file in path.glob("model*")} == sizes_with_estimator

    loaded = KumoTabularMediumV2Model.load(str(path))
    assert loaded._uncached_estimator is None
    np.testing.assert_array_equal(loaded.predict_proba(query), expected)
    np.testing.assert_array_equal(loaded.predict_proba(query), expected)
    assert build_count == 2
