"""Select a patch weight per fold by validation RMSE and freeze it for the next year."""
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import score

WEIGHTS = (0., .25, .5, .75, 1.)
KEYS = ["fold", "ticker", "date"]


def align(baseline, neural):
    indexed = baseline.set_index(KEYS)
    if not indexed.index.is_unique or set(neural.seed) != {576, 577, 578}:
        raise ValueError("Expected unique baseline dates and all three patch seeds")
    for seed, group in neural.groupby("seed"):
        group = group.set_index(KEYS)
        if not group.index.is_unique or not group.index.sort_values().equals(indexed.index.sort_values()):
            raise ValueError("Unmatched patch and GARCH forecasts")
        group = group.loc[indexed.index]
        np.testing.assert_allclose(group.target, indexed.target, rtol=1e-6)
        yield seed, indexed.target, indexed.garch, group.forecast


def evaluate(baseline, neural, weights):
    rows = []
    for seed, target, garch, patch in align(baseline, neural):
        for weight in weights:
            forecast = weight * patch + (1 - weight) * garch
            rows.append(dict(seed=seed, weight=weight, **score(target, forecast)))
    return pd.DataFrame(rows)


def main():
    results = Path("results")
    baseline = pd.read_csv("data/prepared/baselines/predictions.csv")
    validation = pd.read_csv(results / "patch_validation.csv.gz")
    test = pd.read_csv(results / "transformer_test_predictions.csv.gz").query("model == 'PatchTransformer'")
    rows = []
    for fold in range(2021, 2025):
        data = baseline.query("fold == @fold")
        grid = evaluate(data.query("split == 'validation'"), validation.query("fold == @fold"), WEIGHTS)
        selected = grid.groupby("weight").rmse.mean().idxmin()
        rows.append(grid.assign(fold=fold, split="validation", selected=grid.weight.eq(selected)))
        scores = evaluate(data.query("split == 'test'"), test.query("fold == @fold"),
                          sorted({0., selected, 1.}))
        rows.append(scores.assign(fold=fold, split="test", selected=scores.weight.eq(selected)))
    pd.concat(rows).to_csv(results / "hybrid_scores.csv", index=False)


if __name__ == "__main__":
    main()
