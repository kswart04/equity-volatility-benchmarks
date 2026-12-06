import pandas as pd
import pytest
import torch

from benchmark.baselines import score
from benchmark.loss_comparison import matched_garch, qlike


def test_qlike_matches_scorer_and_has_finite_gradients():
    forecast = torch.tensor([0., .2, .6, .1], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0., .4, .3, 0.], dtype=torch.float64)
    loss = qlike(forecast, target)
    assert loss.item() == pytest.approx(score(target, forecast.detach())["qlike"])
    loss.backward()
    assert torch.isfinite(forecast.grad).all()
    assert forecast.grad[1] < 0 < forecast.grad[2]


def test_garch_matching_checks_dates_and_targets():
    meta = pd.DataFrame({"ticker": ["A", "A"], "date": [1, 2]})
    split = {"metadata": meta, "target": [.1, .2]}
    predictions = meta.assign(target=[.1, .2], garch=[.1, .2]).iloc[::-1]
    assert matched_garch(split, predictions)["rmse"] == 0
    with pytest.raises(AssertionError):
        matched_garch(split, predictions.assign(target=.3))
    with pytest.raises(KeyError):
        matched_garch(split, predictions.iloc[:1])
