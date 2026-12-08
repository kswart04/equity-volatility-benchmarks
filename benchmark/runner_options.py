"""Year selection and offline default data for existing evaluation commands."""
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from filelock import FileLock

from .data import TEST_YEARS, SUPPORTED_TEST_YEARS

DEFAULT_RUN_YEARS = SUPPORTED_TEST_YEARS
COMBINED_DATA = Path('data/combined-2021-2025/prepared')


def checked_years(years):
    years = tuple(DEFAULT_RUN_YEARS if years is None else years)
    if not years or len(set(years)) != len(years) or any(y not in SUPPORTED_TEST_YEARS for y in years):
        raise ValueError('Select distinct supported test years (2021–2025)')
    return years


def prepare_default_data(prepared, *, handoff=Path('handoff/prepared-data-2025.zip'), extension_only=False):
    """Install the archived 2025 fold or build the combined snapshot offline."""
    from .io import build_dataset, sha256, write_json
    prepared, handoff = Path(prepared), Path(handoff)
    destination = prepared.parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination.parent/f'.{destination.name}.lock'), timeout=0):
        if prepared.exists():
            if not (prepared/'manifest.json').is_file():
                raise ValueError(f'Incomplete prepared data: {prepared}; choose a fresh --data path')
            return
        if destination.exists():
            raise FileExistsError(f'Dataset destination exists: {destination}; choose a fresh --data path')
        expected = handoff.with_suffix('.sha256').read_text().split()[0]
        if sha256(handoff) != expected:
            raise ValueError('2025 handoff checksum mismatch')
        with tempfile.TemporaryDirectory(prefix='.preparing-', dir=destination.parent) as temporary:
            if extension_only:
                print('Extracting the checked 2025 handoff', flush=True)
                with ZipFile(handoff) as archive:
                    archive.extractall(temporary)
                (Path(temporary)/'data/extension-2025').rename(destination)
                return
            print('Preparing all five folds offline from the checked 2025 handoff', flush=True)
            stage = Path(temporary)/'dataset'
            raw = stage/'raw'
            raw.mkdir(parents=True)
            with ZipFile(handoff) as archive:
                for name in ('prices.csv','prices.source.json'):
                    (raw/name).write_bytes(archive.read('data/extension-2025/raw/'+name))
            build_dataset(raw/'prices.csv', stage/'prepared', years=DEFAULT_RUN_YEARS)
            path = stage/'prepared/manifest.json'
            manifest = json.loads(path.read_text())
            manifest['raw_path'] = str((destination/'raw/prices.csv').resolve())
            manifest['output_path'] = str(prepared.resolve())
            write_json(path, manifest)
            stage.rename(destination)


def add_years_argument(parser):
    parser.add_argument('--years', type=int, nargs='+', choices=SUPPORTED_TEST_YEARS,
                        help='Test years; default: 2021–2025. Use --years 2025 for 2025 only.')


def resolve_paths(parser, args):
    """Default to all five years, with combined data and separate result files."""
    try:
        years = checked_years(args.years)
    except ValueError as error:
        parser.error(str(error))
    combined = 2025 in years and len(years) > 1
    default_data = COMBINED_DATA if combined else Path('data/extension-2025/prepared' if years == (2025,) else 'data/prepared')
    data = args.data or default_data
    if args.data is None and 2025 in years:
        prepare_default_data(data, extension_only=not combined)
    output = args.output or (Path('results') if years == TEST_YEARS else
                            Path('results')/('2021-2025' if years == DEFAULT_RUN_YEARS else '-'.join(map(str,years))))
    return years, data, output
