import argparse
from pathlib import Path
from .io import download_prices, build_dataset
from .baselines import run_baselines


def main():
    parser = argparse.ArgumentParser(description="Checked equity-volatility benchmark data")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Explicitly fetch Yahoo data for all ten stocks")
    download.add_argument("--output", type=Path, default=Path("data/raw/prices.csv"))
    build = sub.add_parser("build", help="Build and check all folds from an existing CSV, offline")
    build.add_argument("--input", type=Path, default=Path("data/raw/prices.csv"))
    build.add_argument("--output", type=Path, default=Path("data/prepared"))
    baselines = sub.add_parser("baselines", help="Evaluate persistence and GARCH on prepared rows")
    baselines.add_argument("--data", type=Path, default=Path("data/prepared"))
    baselines.add_argument("--output", type=Path, help="Write a fresh baseline export outside the prepared snapshot")
    args = parser.parse_args()
    try:
        if args.command == "download":
            result = download_prices(args.output)
            print(f"Downloaded and validated {len(result):,} rows to {args.output}")
        elif args.command == "build":
            result = build_dataset(args.input, args.output)
            print(f"All dataset checks {result['status']}; outputs: {args.output}")
        else:
            output = args.output or args.data / "baselines"
            result = run_baselines(args.data, output=output)
            print(f"Saved {len(result)} baseline metric rows in {output}")
    except (ValueError, RuntimeError, FileExistsError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
