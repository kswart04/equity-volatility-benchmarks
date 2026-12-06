"""Compare each Transformer directly with each recurrent model."""
from pathlib import Path

import pandas as pd

from .bootstrap_comparison import bootstrap_comparison
from .compare_forecasts import align_forecasts, load_saved_forecasts


def main():
    results = Path("results")
    baseline, forecasts = align_forecasts(*load_saved_forecasts(results), require_all_tickers=True)
    tables = [
        bootstrap_comparison(baseline, forecasts, reference=model, comparators=("LSTMModel", "GRUModel"))
        for model in ("DailyTransformer", "PatchTransformer")
    ]
    pd.concat(tables, ignore_index=True).to_csv(results / "neural_comparison.csv", index=False)


if __name__ == "__main__":
    main()
