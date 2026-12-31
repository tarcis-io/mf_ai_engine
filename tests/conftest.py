"""Shared test support for the fixture-backed integration tests.

The two integration suites (``test_annotation_fixtures.py`` and
``test_abundance_fixtures.py``) run every check against the same committed export
sets under ``tests/fixtures/batch_N/``. The ``TESTS_DIR`` constant, the batch-id
list, and the CSV/TSV loader they share are collected here so there is one
definition.

pytest makes ``conftest.py`` importable from any test module in this directory
(the default ``prepend`` import mode puts ``tests/`` on ``sys.path``), so each
suite does ``from conftest import TESTS_DIR, BATCH_IDS, load_records``.

What is *not* shared lives in each suite: the ``Dataset`` dataclass (the two
suites need different per-dataset fields) and the per-suite ``ds`` / ``loaded``
fixtures (the loaded objects differ by processor).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd

# Directory holding the tests and the ``fixtures/`` tree.
TESTS_DIR = Path(__file__).parent

# The committed export sets. Adding a batch directory plus the matching registry
# entry in a suite is all it takes to run the whole suite against it.
BATCH_IDS = [f"batch_{i}" for i in range(4)]


def load_records(path: Path, *, sep: str = ",") -> list[dict[str, Any]]:
    """Load a committed fixture as records; a missing one is a broken checkout.

    ``low_memory=False`` suppresses pandas' mixed-dtype chunking warning on very
    wide files and has no effect on the records handed to the processor. The return
    is narrowed to ``list[dict[str, Any]]`` (the processors' records boundary):
    ``to_dict("records")`` is typed ``list[dict[Hashable, Any]]``, but fixture CSV
    headers are always ``str``, so callers get the boundary type without each adding
    its own cast.
    """
    assert path.exists(), f"committed fixture missing: {path}"
    frame = pd.read_csv(path, sep=sep, low_memory=False)
    return cast("list[dict[str, Any]]", frame.to_dict("records"))


def _int_ids(records: list[dict], key: str) -> set[int]:
    """Feature ids in ``records[key]`` coerced to int the way the processor does.

    The shared ``pd.to_numeric(...).dropna()`` id-set idiom, in one place: both
    fixture suites derive expected feature-id sets straight from the raw inputs.
    """
    col = pd.to_numeric(pd.Series([r.get(key) for r in records]), errors="coerce")
    return {int(v) for v in col.dropna()}


def _num(value: Any) -> float:
    """Coerce one scalar cell to float, non-numeric/blank -> NaN.

    ``Any`` sidesteps a stub gap: raw ``dict.get`` values are ``Any | None``, which
    to_numeric's stubs reject as a scalar though it coerces them fine. Shared by the
    fixture suites for cell-level expectations recomputed from the raw files.
    """
    return cast(float, pd.to_numeric(value, errors="coerce"))
