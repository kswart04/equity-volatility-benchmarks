import numpy as np
import pytest

from benchmark.feature_study import MASKS, mask_inputs


@pytest.mark.parametrize("condition", MASKS)
def test_feature_masks_preserve_targets_and_active_inputs(condition):
    split = dict(x=np.ones((2, 20, 3)), ticker_id=np.array([1, 2]), target=np.array([.2, .3]))
    mask_inputs(split, condition)
    for i, name in enumerate(("returns", "volatility", "volume")):
        active = condition != f"no_{name}" and (not condition.endswith("_only") or condition == f"{name}_only")
        assert (split["x"][:, :, i] == int(active)).all()
    np.testing.assert_array_equal(split["ticker_id"], [0, 0] if condition == "no_ticker" else [1, 2])
    np.testing.assert_array_equal(split["target"], [.2, .3])
