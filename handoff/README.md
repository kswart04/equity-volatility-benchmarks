# Prepared-data handoff

`prepared-data-2018-2024.zip` contains the exact Yahoo Finance raw CSV, all four
model-ready evaluation folds, sample and check reports, and statistical baseline
results. It excludes Python environments and Yahoo cookie/timezone caches.

Use Python 3.12 from the project root. Verify the SHA-256 digest, then extract
the archive once into a fresh checkout or submission copy.

```sh
python -c "from hashlib import sha256; from pathlib import Path; p = Path('handoff/prepared-data-2018-2024.zip'); assert sha256(p.read_bytes()).hexdigest() == p.with_suffix('.sha256').read_text().split()[0]"
python -m zipfile -e handoff/prepared-data-2018-2024.zip .
```

The archive supplies the project snapshot offline. Extracted raw and prepared
files are ignored by Git. [Environment setup](../README.md#set-up-the-project) ·
[Data layout](../docs/data-handoff.md)

Archive SHA-256: recorded in `prepared-data-2018-2024.sha256` beside this file.
The archive's manifest also contains hashes for all original dataset exports.

## Additional held-out 2025 data

`prepared-data-2025.zip` supplies the isolated 2025 fold under
`data/extension-2025/`, with raw continuation, provenance and an independent
audit. It does not replace the original archive. [Load and verify](../docs/data-2025.md).
