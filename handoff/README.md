# Prepared data for Keanu and James

`prepared-data-2018-2024.zip` contains the exact Yahoo Finance raw CSV, all four
model-ready evaluation folds, sample and check reports, and statistical baseline
results. It excludes Python environments and Yahoo cookie/timezone caches.

From this repository's root, extract it once with Python (no downloads needed):

```bash
python -m zipfile -e handoff/prepared-data-2018-2024.zip .
```

Then follow [the handoff instructions](../docs/data-handoff.md) to install the
dependencies and load `data/prepared`. The models do not need any changes.
Raw/prepared files remain ignored by Git; the small archive is the shared snapshot.

Archive SHA-256: recorded in `prepared-data-2018-2024.sha256` beside this file.
The archive's manifest also contains hashes for all original dataset exports.
