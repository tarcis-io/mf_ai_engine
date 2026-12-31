"""Record-level primitives shared by every processor.

A *record* is a single table row as a mapping of column name -> value; a table is
a ``list`` of them. These helpers operate on that boundary representation and carry
no processor-specific knowledge, so both processors import them from here rather
than from each other.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd

type Record = dict[str, Any]
type Records = list[Record]


def _check_records(records: Any, name: str) -> None:
    """Raise a clear ``TypeError`` unless ``records`` is a list of mappings.

    The common slip is handing a processor the ``DataFrame`` the records come from
    (or a list of non-dicts), which otherwise fails deep inside pandas; this guard
    names the offending field instead. A ``list`` is required — not any iterable, so
    a ``DataFrame`` or generator can't be silently half-consumed — while rows need
    only be ``Mapping`` (not ``dict``), and an empty list is valid.
    """
    if not isinstance(records, list):
        raise TypeError(
            f"{name} must be a list of record dicts, got {type(records).__name__}; "
            f"if you have a DataFrame, pass df.to_dict('records')"
        )
    for i, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise TypeError(
                f"{name}[{i}] must be a record dict (mapping of column -> value), "
                f"got {type(row).__name__}"
            )


def _to_finite_numeric(values: Any) -> pd.Series:
    """Coerce a column of cells to numeric, with non-finite values masked to NaN.

    The single numeric-coercion rule for the whole package, so the two processors
    treat messy cells identically and can't drift apart. Two steps:

    * ``pd.to_numeric(errors="coerce")`` — blanks, ``None``, and non-numeric text
      (and numbers written as strings, which *do* parse) become NaN / their number;
    * ``.where(np.isfinite(...))`` — ``±inf`` (whether it arrived as a float or
      parsed from ``"inf"``) is then masked to NaN as well.

    So a zero stays a real measurement while every "not a usable number" form —
    blank, junk, or infinite — collapses to a single NaN the callers drop or render
    as ``None``. Callers that build a plain-``float`` output still guard the reduced
    *scalar* with ``np.isfinite`` too, because a finite-input reduction (e.g. a
    ``sum`` that overflows) can itself produce ``inf``.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    return cast(pd.Series, numeric.where(np.isfinite(numeric)))


def _to_float_or_none(value: Any) -> float | None:
    """A reduced numeric scalar as a plain ``float``, or ``None`` if not usable.

    The shared "numeric cell -> output value" rule for both processors: a blank
    (``NaN`` / ``pd.NA``) and any non-finite value — including an ``inf`` a finite
    reduction overflowed into — become ``None``; every finite value becomes a plain
    Python ``float`` (never a numpy scalar or a ``bool``). ``pd.notna`` short-circuits
    before ``np.isfinite``, so a blank never reaches the ``float`` call.
    """
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _first_present(columns: Any, candidates: list[str]) -> str | None:
    """Return the first column name from ``candidates`` present in ``columns``.

    ``columns`` is materialised to a ``set`` first, so a pandas ``Index`` / numpy array
    of labels tests membership in ``O(1)`` (and ``in`` can't return a numpy bool).
    """
    cols = set(columns)
    return next((col for col in candidates if col in cols), None)


def _ordered_columns(records: Records) -> list[str]:
    """The union of the records' keys, in first-seen order.

    Matches ``DataFrame(records).columns`` without building the (possibly very wide)
    frame. The full scan (not just the first record) tolerates ragged records;
    ``dict.fromkeys`` is the ordered set. First-seen order is what makes id-candidate
    precedence and within-group column order deterministic.
    """
    return list(dict.fromkeys(key for record in records for key in record))


def _isna_scalar(value: Any) -> bool:
    """True for ``None`` and any pandas NA *scalar* (``NaN``, ``pd.NA``, ``NaT``).

    The package's single scalar-safe NA test. Via ``pd.isna`` it also catches ``pd.NA``
    (which ``is None`` misses), the blank pandas' nullable / pandas>=3 string dtypes
    carry through ``to_dict("records")``. An array-like — whose ``pd.isna`` truthiness
    raises — is swallowed as ``False`` rather than mistaken for a scalar NA.
    """
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _to_text(value: Any) -> str:
    """Render a text-column cell as a string; blank / non-finite / NA -> "".

    An integer-valued float renders without the trailing ``.0`` (``1.0`` -> ``"1"``),
    matching how the same value reads as a feature id. The ``(float, np.floating)``
    checks matter because ``np.float32`` does not subclass ``float`` yet pandas hands
    back either; the render is ``str(value)`` not ``str(float(value))``, so widening
    ``np.float32(0.1)`` can't leak ``"0.10000000149011612"``.
    """
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return ""
    if _isna_scalar(value):
        return ""
    # np.floating has no typed is_integer() in the stubs, so test via float().
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _by_feature_id(records: Records) -> dict[object, Record]:
    """Index records by their ``Feature ID`` — ``{feature_id: record}``.

    Backs the ``by_id`` property of both result types. Built fresh from ``records``
    on each call, so it reflects later edits to the list; one record per feature in
    normal output, so ids are unique, but if the list has been edited to repeat an
    id the last record for it wins (ordinary dict-comprehension behaviour). Raises
    ``KeyError`` if a record lacks ``Feature ID``.
    """
    return {record["Feature ID"]: record for record in records}


def _emit_records(
    ordered_ids: list[Any], columns: Mapping[str, list[Any]]
) -> Records:
    """Assemble ``{"Feature ID": fid, **each column's i-th value}`` per id, in order.

    Each list in ``columns`` is aligned to ``ordered_ids`` (its ``i``-th value belongs
    to ``ordered_ids[i]``). Both processors build their output through here, so the
    ``Feature ID``-keyed record shape (the key :func:`_by_feature_id` reads back) is
    defined once. The id keeps its exact Python type from ``ordered_ids``.
    """
    return [
        {"Feature ID": fid, **{col: values[i] for col, values in columns.items()}}
        for i, fid in enumerate(ordered_ids)
    ]


class _FeatureIndexed(ABC):
    """Mixin giving a result dataclass a ``by_id`` view keyed by ``Feature ID``.

    ``AnnotationResult`` and ``AbundanceResult`` both expose their records keyed by
    Feature ID through the same :func:`_by_feature_id` logic; this holds that one
    shared ``by_id`` so neither repeats it. Each concrete result implements the abstract
    :attr:`_feature_records` to return its own records list — the field name differs
    between them (``annotations`` vs ``abundances``), so the records are reached through
    that accessor rather than a fixed attribute. ``__slots__ = ()`` keeps the
    subclasses' ``slots=True`` layout (no stray ``__dict__``).
    """

    __slots__ = ()

    @property
    @abstractmethod
    def _feature_records(self) -> Records:
        """The result's records list; each concrete result returns its own field."""
        ...

    @property
    def by_id(self) -> dict[object, Record]:
        """The records keyed by ``Feature ID`` (see :func:`_by_feature_id`)."""
        return _by_feature_id(self._feature_records)
