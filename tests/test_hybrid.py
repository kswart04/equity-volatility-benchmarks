import pandas as pd
import pytest

from benchmark.hybrid import evaluate


def test_held_out_blend_and_alignment():
    base = pd.DataFrame(dict(date=[1, 2], ticker="A", fold=2021, target=[.2, .4], garch=[.1, .3]))
    patch = pd.concat([base.assign(seed=s, forecast=[.3, .5]) for s in (576, 577, 578)]).iloc[::-1]
    out = evaluate(base, patch, [0, .5, 1])
    assert out.query("weight == .5").rmse.max() < 1e-10
    assert out.query("weight == 1").rmse.mean() == pytest.approx(.1)
    with pytest.raises(ValueError):
        evaluate(base, patch.iloc[1:], [.5])
    with pytest.raises(AssertionError):
        evaluate(base, patch.assign(target=.6), [.5])
