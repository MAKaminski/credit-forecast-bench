"""Save a run to a file, so that runs can be compared over time."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .metrics import SEED

PACKAGES = ("credit-forecast-bench", "numpy", "pandas", "scikit-learn")


def save(path, rows: list[dict], draws: int, force: bool = False) -> None:
    """Write the rows with what is needed to repeat the run. Raises FileExistsError unless `force` is set."""
    record = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "draws": draws,
        "platform": platform.platform(),
        "versions": {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}},
        "rows": rows,
    }
    with Path(path).open("w" if force else "x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
