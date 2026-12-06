"""Shared explicit year selection for existing evaluation commands."""
from pathlib import Path

from .data import TEST_YEARS, SUPPORTED_TEST_YEARS


def checked_years(years):
    years = tuple(TEST_YEARS if years is None else years)
    if not years or len(set(years)) != len(years) or any(y not in SUPPORTED_TEST_YEARS for y in years):
        raise ValueError('Select distinct supported test years (2021–2025)')
    return years


def add_years_argument(parser):
    parser.add_argument('--years', type=int, nargs='+', choices=SUPPORTED_TEST_YEARS,
                        help='Test years; default: original 2021–2024 schedule. Use --years 2025 for the extension.')


def resolve_paths(parser, args):
    """Choose the matching snapshot and isolate new-year results by default."""
    try:
        years = checked_years(args.years)
    except ValueError as error:
        parser.error(str(error))
    if 2025 in years and years != (2025,) and args.data is None:
        parser.error('Mixed historical/2025 years require --data with all selected prepared folds')
    data = args.data or Path('data/extension-2025/prepared' if years == (2025,) else 'data/prepared')
    output = args.output or (Path('results') if years == TEST_YEARS else Path('results')/'-'.join(map(str,years)))
    return years, data, output
