"""AbundanceProcessor — per-feature × per-sample-type abundances from a feature table.

Where :class:`AnnotationProcessor` answers *what* each feature is, this answers *how
much* of it there is per sample group: it reads the MZmine/GNPS **feature table** —
whose per-sample columns carry peak area (and, in the full MZmine export, other
per-sample metrics) — and collapses them into one value per **sample type** for a
chosen ``measure``, using the filename→type mapping in ``metadata.csv``.

Like the annotation side it is **I/O-free** (records in, records out; pandas only
internally) and canonicalises feature ids with the *same*
:func:`~mf_ai_engine.processors._ids._canonical_id`, so an :class:`AbundanceResult`
joins one-to-one onto an annotation table on ``Feature ID``.

Grain
-----
One record per feature **in the feature table** (keyed by ``row ID`` / ``id`` /
``featureID``) — the quantitative counterpart of the annotation table, and usually a
*superset* of it. Callers left-join the two on ``Feature ID``; an annotated feature
with no feature-table row simply has no abundance row.

Sample → sample-type mapping
----------------------------
Each sample is an intensity **column**, in one of two auto-detected conventions:

* reformatted GNPS export — ``"<sample> Peak area"`` (area only);
* full MZmine export — ``"datafile:<sample>:<metric>"`` (every per-sample metric).

``metadata`` (``metadata.csv``) maps each sample's filename to its group; see
:class:`AbundanceInput` for the column conventions. It is de-duplicated on filename
(first wins), and a blank filename/group, a sample column with no metadata row, and a
metadata row whose file has no column each drop out. Should one sample appear under
*both* conventions it still feeds its group once (first column in table order), never
twice. A ``sample_type_field`` that no metadata row carries is a misconfiguration, not
a drop-out — it raises ``ValueError``. Other empty outcomes (a ``measure`` the export
lacks, a grouping that maps nothing, or a missing feature-id column) return an empty
result by default; ``strict=True`` turns them into a ``ValueError`` naming the reason
and the sample / column counts.

Aggregation
-----------
For each feature × sample type the group's per-sample ``measure`` values are combined
with ``statistic`` (default ``"mean"``; also ``"sum"``, ``"max"``, ``"min"``,
``"median"``, ``"count"``). **A zero is a real measurement** and counts (mean of
``[0, 0, 600]`` is ``200``); a blank, non-numeric, or non-finite (``±inf``) cell is
"not measured" and excluded *before* the reducer — the same rule for every statistic,
so a stray ``inf`` is dropped rather than skewing one statistic while poisoning
another. A group with no usable value yields ``None`` (``count`` yields ``0``). Output
values are plain ``float`` or ``None`` (``count`` is a float too, for a uniform
column).

Measure
-------
``measure`` picks which per-sample metric is aggregated (default ``"area"``; the full
set is in :data:`Measure`): intensity, ``m/z`` and RT with their ranges, peak shape,
and per-sample count metrics. Only ``"area"`` exists in the reformatted GNPS export;
every other metric lives solely in the full MZmine export, so requesting one on the
reformatted table yields an empty result. ``"detection_rate"`` is special: it reads
each sample's ``feature_state`` and reports the fraction ``DETECTED`` per group
(``ESTIMATED``/gap-filled and ``UNKNOWN``/absent both count as not detected), so it
ignores ``statistic`` and always lies in ``[0, 1]``.

Output columns are the sorted sample types present in the metadata (those with at
least one matching sample column); their order is :attr:`AbundanceResult.sample_types`.

Grouping by one field or several
--------------------------------
:meth:`AbundanceProcessor.process` groups by a single ``sample_type_field``;
:meth:`~AbundanceProcessor.process_fields` runs that collapse for several fields at
once, returning ``{field: AbundanceResult}`` (always a dict, keyed by *field* name so
per-field tables never collide). :func:`candidate_fields` lists the columns worth
offering. See those methods for the selection rules.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import pandas as pd

from mf_ai_engine.processors._ids import (
    _FEATURE_TABLE_ID_CANDIDATES,
    _MISSING_ID,
    _canonical_id,
    _sort_key,
)
from mf_ai_engine.processors._records import (
    Record,
    Records,
    _check_records,
    _emit_records,
    _FeatureIndexed,
    _first_present,
    _ordered_columns,
    _to_finite_numeric,
    _to_float_or_none,
    _to_text,
)
from mf_ai_engine.processors.base import Processor

# ---------------------------------------------------------------------------
# Schema / configuration
# ---------------------------------------------------------------------------

# Feature-id column candidates: aliased (not redeclared) from the shared list in the
# neutral _ids.py, so this and the annotation processor key features identically (see
# the _ids.py module docstring for why that guarantees the one-to-one join).
_FEATURE_ID_CANDIDATES = _FEATURE_TABLE_ID_CANDIDATES

# Metadata columns. The filename column is matched case-insensitively (real exports
# spell it "filename" or "Filename"); the sample-type field is matched exactly, as
# it is caller-chosen (a case-insensitive guess there could pick the wrong column).
_METADATA_FILENAME = "filename"
_DEFAULT_SAMPLE_TYPE_FIELD = "ATTRIBUTE_Sample_Type"

# The two per-sample column conventions (see the module docstring): a reformatted-GNPS
# "<sample> Peak area" suffix, and a full-MZmine "datafile:<sample>:<metric>" prefix.
_REFORMATTED_SUFFIX = " Peak area"
_FULL_PREFIX = "datafile:"

# Supported aggregation statistics -> the pandas Series reducer each maps to. Each
# reducer runs on the non-missing values of a group (``skipna`` is irrelevant as
# missing values are dropped first); ``count`` is the number of such values.
# ``Statistic`` is the single source of truth: the public type for the ``statistic``
# argument (so a typed caller's bad value is a static error), with ``_STATISTICS``
# — the runtime-validation set that also guards untyped callers — derived from it so
# the two can't drift.
Statistic = Literal["mean", "sum", "max", "min", "median", "count"]
_STATISTICS: tuple[Statistic, ...] = get_args(Statistic)

# Each statistic maps to the pandas row-wise reducer it runs on a group's numeric
# frame. An explicit table — rather than ``getattr(numeric, statistic)`` — keeps the
# dispatch closed: only these reducers can run, so an unexpected ``statistic`` is a
# clean ``KeyError`` instead of an arbitrary ``DataFrame`` method call. The keys mirror
# ``_STATISTICS`` exactly (a test pins it), so the public ``Statistic`` type and the
# runtime dispatch can't drift.
_STATISTIC_REDUCERS: dict[Statistic, Callable[[pd.DataFrame], pd.Series]] = {
    # mean / max / min / median skip NaN; an all-NaN row yields NaN.
    "mean": lambda numeric: numeric.mean(axis=1),
    # min_count=1 so an all-NaN row yields NaN ("nothing measured"), not 0.
    "sum": lambda numeric: numeric.sum(axis=1, min_count=1),
    "max": lambda numeric: numeric.max(axis=1),
    "min": lambda numeric: numeric.min(axis=1),
    "median": lambda numeric: numeric.median(axis=1),
    # count: the number of measured (non-NaN) values, as float for a uniform column.
    "count": lambda numeric: numeric.count(axis=1).astype(float),
}

# Supported per-sample measures. A measure is the exact ``<metric>`` suffix of the full
# MZmine export's "datafile:<sample>:<metric>" columns, so nested range metrics keep
# their colon (e.g. "mz_range:max"). See the module docstring for the semantics (area is
# the only measure in the reformatted GNPS export; "detection_rate" reads each sample's
# "feature_state" and ignores ``statistic``). Single source of truth for the ``measure``
# argument, like ``Statistic``; ``_MEASURES`` is derived from it.
Measure = Literal[
    # Intensity.
    "area", "height", "intensity_range:min", "intensity_range:max",
    # m/z (value and range).
    "mz", "mz_range:min", "mz_range:max",
    # Retention time (value, range, and distance from the MS2 apex).
    "rt", "rt_range:min", "rt_range:max", "rt_ms2_apex_distance",
    # Peak shape.
    "fwhm", "asymmetry_factor", "tailing_factor",
    # Per-sample charge, isotope-peak count, and MS2-scan count.
    "charge", "isotopes", "fragment_scans",
    # Special: fraction DETECTED (reads "feature_state"), ignores ``statistic``.
    "detection_rate",
]
_MEASURES: tuple[Measure, ...] = get_args(Measure)


def _sample_of_column(column: str, measure: str = "area") -> str | None:
    """Return the sample name encoded in a per-sample ``measure`` column, or ``None``.

    ``measure`` selects which metric the column must carry (see :data:`_MEASURES`).
    The full MZmine export names every metric ``"datafile:<sample>:<metric>"``
    (``detection_rate`` reads the per-sample ``feature_state``); the reformatted GNPS
    export carries only area, as ``"<sample> Peak area"``. Any other column — a
    different metric, m/z, RT, a taxonomy field, ... — returns ``None`` and is ignored.
    """
    # Full MZmine export: datafile:<sample>:<metric>.
    metric = "feature_state" if measure == "detection_rate" else measure
    full_suffix = f":{metric}"
    if (
        column.startswith(_FULL_PREFIX)
        and column.endswith(full_suffix)
        and len(column) > len(_FULL_PREFIX) + len(full_suffix)
    ):
        return column[len(_FULL_PREFIX) : -len(full_suffix)]
    # Reformatted GNPS export: "<sample> Peak area" (area only).
    if (
        measure == "area"
        and column.endswith(_REFORMATTED_SUFFIX)
        and len(column) > len(_REFORMATTED_SUFFIX)
    ):
        return column[: -len(_REFORMATTED_SUFFIX)]
    return None


# ---------------------------------------------------------------------------
# I/O containers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AbundanceInput:
    """Inputs for :class:`AbundanceProcessor`.

    ``feature_table`` is the per-feature table (records); ``metadata`` is the
    sample-grain ``metadata.csv`` mapping each filename to a sample type.
    ``sample_type_field`` selects the metadata column to group by (default
    ``ATTRIBUTE_Sample_Type``). ``statistic`` combines replicate samples (default
    ``"mean"``; see :data:`Statistic`) and ``measure`` picks the per-sample metric
    (default ``"area"``; see :data:`Measure`). ``strict`` (default ``False``) surfaces
    *why* an otherwise-empty result is empty rather than returning it silently.

    See the module docstring for the column conventions, the filename/sample-type
    matching, and the empty-vs-error (and ``strict``) rules — stated once there.
    """

    feature_table: Records = field(default_factory=list)
    metadata: Records = field(default_factory=list)
    sample_type_field: str = _DEFAULT_SAMPLE_TYPE_FIELD
    statistic: Statistic = "mean"
    measure: Measure = "area"
    strict: bool = False


@dataclass(slots=True)
class AbundanceResult(_FeatureIndexed):
    """Output of :class:`AbundanceProcessor`: the per-feature abundance records.

    ``abundances`` is one record per feature: ``{"Feature ID": fid, "<type>": value,
    ...}`` with one key per entry of ``sample_types``. ``sample_types`` is the
    ordered list of sample-type columns present in every record. ``by_id`` (keying the
    records by ``Feature ID``) comes from :class:`_FeatureIndexed`.
    """

    abundances: Records = field(default_factory=list)
    sample_types: list[str] = field(default_factory=list)

    @property
    def _feature_records(self) -> Records:
        return self.abundances


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _filename(row: Record) -> object:
    """Return a record's filename cell, matching the key case-insensitively.

    Real exports spell the column ``filename`` or ``Filename``; the first key equal
    to ``filename`` ignoring case wins (keys are compared in iteration order, which
    for a record from one CSV is the header order).
    """
    for key, value in row.items():
        if isinstance(key, str) and key.lower() == _METADATA_FILENAME:
            return value
    return None


def _as_label(value: object) -> str | None:
    """Normalise a metadata cell to a non-blank text label, or ``None``.

    Both the filename and the sample-type group key are used as text, so any cell
    is rendered with the shared :func:`_to_text` (a blank / NaN / NA / non-finite
    cell becomes ``""``) and then rejected if it is empty or whitespace-only. This
    is what lets a **numeric** group label — an ``ATTRIBUTE_Batch`` of ``1``, a
    concentration, a dilution, any column whose cells a CSV reader hands back as
    ``int``/``float`` — group as the text ``"1"`` rather than being silently
    dropped. It mirrors the intensity path, which already coerces numbers written
    as strings; neither side should be fussy about the other's types.
    """
    text = _to_text(value)
    return text if text.strip() else None


def _require_sample_type_field(columns: list[str], sample_type_field: str) -> None:
    """Raise ``ValueError`` if ``sample_type_field`` names no metadata column.

    This implements the module docstring's exact-match rule: because
    ``sample_type_field`` is matched exactly (unlike the filename column), a typo or a
    field this batch lacks raises here — naming the available columns — rather than
    mapping nothing and returning a silently empty result. Metadata with no columns at
    all (an empty list, or empty rows) is the legitimate empty-input case and is left
    alone. ``columns`` is the metadata's ordered column names (from
    :meth:`AbundanceProcessor._resolve`).
    """
    if columns and sample_type_field not in columns:
        available = ", ".join(str(col) for col in columns)
        raise ValueError(
            f"sample_type_field {sample_type_field!r} not found in metadata; "
            f"available columns: {available}. Pass one of these as sample_type_field."
        )


def _require_nonempty_result(
    resolved: _Resolved,
    sample_type_field: str,
    sample_type: dict[str, str],
    id_col: str | None,
) -> None:
    """Under ``strict``, raise explaining an empty result that looks misconfigured.

    Called by :meth:`AbundanceProcessor._result_for_field` only when it is about to
    return an empty result and ``strict`` is set. Genuinely empty inputs (no feature
    table columns, or no metadata columns) are a legitimate empty result and left alone,
    mirroring :func:`_require_sample_type_field`. Otherwise the emptiness is a likely
    misconfiguration — no feature-id column, or a ``measure`` / grouping that lines up
    with nothing — so this raises a ``ValueError`` naming the reason and the matched
    sample / column counts, so a caller can tell "wrong input" from "nothing matched".
    """
    if not resolved.columns or not resolved.metadata_columns:
        return  # nothing to work with — a legitimate empty result, not a misconfig
    if id_col is None:
        candidates = ", ".join(_FEATURE_ID_CANDIDATES)
        raise ValueError(
            "strict=True and the abundance result is empty: the feature table has "
            f"no recognised feature-id column (looked for {candidates}). Add one of "
            "those columns, or leave strict unset for an empty result."
        )
    measure_cols = sum(
        1
        for col in resolved.columns
        if _sample_of_column(col, resolved.measure) is not None
    )
    raise ValueError(
        f"strict=True and the abundance result is empty: measure "
        f"{resolved.measure!r} grouped by {sample_type_field!r} matched "
        f"{measure_cols} sample column(s) and {len(sample_type)} mapped metadata "
        f"sample(s), but none lined up. Check that this export carries "
        f"{resolved.measure!r} (the reformatted GNPS export carries only 'area') "
        "and that metadata filenames match the sample columns, or leave strict "
        "unset for an empty result."
    )


def _sample_type_map(metadata: Records, sample_type_field: str) -> dict[str, str]:
    """Build ``{filename: sample_type}`` from the metadata records.

    First row per ``filename`` wins (metadata carries occasional duplicate rows);
    a row with a blank/missing filename or a blank/missing sample type is skipped.
    The filename column is matched case-insensitively (``filename`` / ``Filename``);
    ``sample_type_field`` is matched exactly. Both values are taken as text (see
    :func:`_as_label`), so a numeric filename or group label is used as its string
    form rather than discarded.
    """
    mapping: dict[str, str] = {}
    for row in metadata:
        filename = _as_label(_filename(row))
        sample_type = _as_label(row.get(sample_type_field))
        if filename is None or sample_type is None:
            continue
        mapping.setdefault(filename, sample_type)
    return mapping


def _column_groups(
    columns: list[str], sample_type: dict[str, str], measure: str
) -> dict[str, list[str]]:
    """Map each sample type to the feature-table columns that feed it, for ``measure``.

    A column is kept only if it is a recognised ``measure`` column (see
    :func:`_sample_of_column`) *and* its sample has a metadata sample type. Preserves
    column order within each group (irrelevant to the order-independent statistics,
    but keeps results stable).

    Each physical **sample** feeds its group once. If a table carries the same sample
    under both column conventions (``"A Peak area"`` *and* ``"datafile:A:area"``) —
    out of spec, but it mustn't double-count — the first column in table order wins
    and the duplicate is dropped, so one sample is never averaged or counted twice.
    """
    groups: dict[str, list[str]] = {}
    seen_samples: set[str] = set()
    for column in columns:
        sample = _sample_of_column(column, measure)
        if sample is None:
            continue
        if sample in seen_samples:
            continue
        stype = sample_type.get(sample)
        if stype is None:
            continue
        seen_samples.add(sample)
        groups.setdefault(stype, []).append(column)
    return groups


def _detected_flag(value: object) -> float:
    """1.0 for a DETECTED ``feature_state`` cell, 0.0 for any other, NaN if blank.

    MZmine marks each sample's feature as ``DETECTED`` (a real peak), ``ESTIMATED``
    (gap-filled) or ``UNKNOWN`` (absent). Detection rate counts only ``DETECTED``, so
    ``ESTIMATED`` and ``UNKNOWN`` both map to ``0.0``; a blank cell is excluded (NaN).
    """
    text = _to_text(value).strip()
    if not text:
        return float("nan")
    return 1.0 if text.upper() == "DETECTED" else 0.0


def _detection_rate(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Per row, the fraction of a group's samples whose ``feature_state`` is DETECTED.

    Row mean of each sample's :func:`_detected_flag` (blank states excluded from the
    denominator). Unlike the intensity statistics it keeps absent (``UNKNOWN``)
    samples in the denominator, so it reflects how often the feature was *truly
    observed*, not how large it was. An all-blank group yields NaN (rendered ``None``).
    """
    flags = frame[columns].map(_detected_flag)
    return flags.mean(axis=1)


def _aggregate(
    frame: pd.DataFrame, columns: list[str], statistic: Statistic, measure: Measure
) -> pd.Series:
    """Combine ``columns`` of ``frame`` row-wise with ``statistic`` (or ``measure``).

    ``measure="detection_rate"`` is handled separately (see :func:`_detection_rate`)
    and ignores ``statistic``. Every other measure is coerced per
    :func:`_to_finite_numeric` (a zero is kept; blanks and ``±inf`` become NaN) and
    reduced by the ``statistic``'s entry in :data:`_STATISTIC_REDUCERS`. Masking
    ``±inf`` *before* the reducer (not just the final scalar) keeps the statistics
    consistent: a stray ``inf`` is dropped like a blank instead of poisoning
    mean/sum/max to NaN while median returns a wrong finite value. A row with no usable
    value yields NaN (``count`` yields 0); returns a float Series.
    """
    if measure == "detection_rate":
        return _detection_rate(frame, columns)
    # Coerce each column directly rather than via DataFrame.apply: _to_finite_numeric
    # already takes a column and returns a finite-masked float Series, so assembling the
    # numeric frame from those skips apply's per-call result-inference/alignment work.
    numeric = pd.DataFrame({col: _to_finite_numeric(frame[col]) for col in columns})
    # A finite-input reduction can still overflow to ±inf (a huge sum); that scalar
    # is masked to None downstream, so silence numpy's overflow warning here. The
    # reducer is looked up by name, not dispatched via getattr, so only a known
    # statistic can run; its entry is typed to return a (row-aligned) Series.
    with np.errstate(over="ignore"):
        return _STATISTIC_REDUCERS[statistic](numeric)


def _build_records(
    frame: pd.DataFrame,
    id_col: str,
    groups: dict[str, list[str]],
    sample_types: list[str],
    statistic: Statistic,
    measure: Measure,
) -> Records:
    """Assemble the per-feature abundance records from the projected frame.

    The final assembly step behind :meth:`AbundanceProcessor._result_for_field`, kept
    a plain module function because it needs no processor state. Canonicalise ids, drop
    missing ones, keep the first row per id, and gather each sample type's aggregated
    value for that row.
    """
    canonical = [_canonical_id(v) for v in frame[id_col]]
    aggregated = {
        stype: _aggregate(frame, cols, statistic, measure).reset_index(drop=True)
        for stype, cols in groups.items()
    }

    first_pos: dict[object, int] = {}
    for pos, fid in enumerate(canonical):
        if fid is _MISSING_ID:
            continue
        first_pos.setdefault(fid, pos)

    ordered_ids = sorted(first_pos, key=_sort_key)
    positions = [first_pos[fid] for fid in ordered_ids]
    # Materialise each aggregate to a NumPy array once so the positional gather is a
    # plain array index, not a per-feature Series.iloc (costly in this loop); scalars
    # are still rendered per-cell for exact float/None typing.
    columns: dict[str, list[float | None]] = {}
    for stype in sample_types:
        values = aggregated[stype].to_numpy()
        columns[stype] = [_to_float_or_none(values[pos]) for pos in positions]
    return _emit_records(ordered_ids, columns)


# ---------------------------------------------------------------------------
# Public: choosing the grouping field(s)
# ---------------------------------------------------------------------------


def candidate_fields(metadata: Records) -> list[str]:
    """The metadata columns usable as a ``sample_type_field``, in header order.

    A caller that wants to *offer* the grouping choice — e.g. ask the user which
    attribute to group by — needs the list of columns worth offering; this returns
    them. A column is a candidate unless it is:

    * the **filename** column (matched case-insensitively, exactly as the mapping
      matches it) — that identifies the sample, it is not a group to collapse into;
    * **unnamed** — a blank/whitespace header (or a non-``str`` key); real exports
      occasionally carry a trailing empty column from a dangling delimiter, which
      names no attribute; or
    * **all-blank** — no row has a non-blank value for it (an empty
      ``ATTRIBUTE_Batch``), so grouping by it would map every sample to nothing and
      yield an empty result.

    Order is the metadata's own first-seen column order (see
    :func:`_ordered_columns`). Every returned name is a valid, exact argument for
    ``sample_type_field`` / :meth:`AbundanceProcessor.process_fields` on this
    metadata — passing one will not trip :func:`_require_sample_type_field`, and it
    maps at least one sample. Metadata with no columns (an empty list, or empty rows)
    yields an empty list. This is exactly the set :meth:`process_fields` falls back
    to when given no explicit selection and the metadata lacks
    ``ATTRIBUTE_Sample_Type``.
    """
    return _candidate_fields(metadata, _ordered_columns(metadata))


def _candidate_fields(metadata: Records, columns: list[str]) -> list[str]:
    """Core of :func:`candidate_fields` over an already-scanned column list.

    Split out so :meth:`AbundanceProcessor.process_fields` can reuse the metadata
    column scan :meth:`~AbundanceProcessor._resolve` already did (``metadata_columns``)
    on the ``fields=None`` path, rather than walking the metadata for its columns a
    second time. ``columns`` must be the metadata's first-seen column order — what
    :func:`_ordered_columns` returns — which the public :func:`candidate_fields`
    wrapper passes.
    """
    # Columns carrying at least one non-blank value, found in a single pass over the
    # cells rather than re-scanning every row once per column. A column with no
    # non-blank value maps every sample to nothing, so it is not a usable grouping.
    nonblank: set[str] = set()
    for row in metadata:
        for key, cell in row.items():
            if isinstance(key, str) and _as_label(cell) is not None:
                nonblank.add(key)

    fields: list[str] = []
    for col in columns:
        name = col if isinstance(col, str) else ""
        if name.strip() == "":  # unnamed column, or a non-str header
            continue
        if name.lower() == _METADATA_FILENAME:  # the sample id, not a grouping
            continue
        if col not in nonblank:
            continue
        fields.append(col)
    return fields


# ---------------------------------------------------------------------------
# The processor
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Resolved:
    """An :class:`AbundanceInput`'s field-independent half, computed once.

    Both :meth:`AbundanceProcessor.process` and
    :meth:`~AbundanceProcessor.process_fields` go through
    :meth:`~AbundanceProcessor._resolve` to build this, so the feature table is
    validated and column-scanned a single time even when several fields are grouped —
    only the per-field grouping and aggregation repeat. Holds the (validated) input
    records, the config, the feature table's ordered column names and resolved
    feature-id column (``None`` when the table carries none), and the metadata's ordered
    column names (for the per-field ``sample_type_field`` check).
    """

    feature_table: Records
    metadata: Records
    statistic: Statistic
    measure: Measure
    columns: list[str]
    id_col: str | None
    metadata_columns: list[str]
    strict: bool


class AbundanceProcessor(Processor[AbundanceInput, AbundanceResult]):
    """Collapse a feature table's per-sample intensities into per-sample-type values.

    Input and output are plain records (``list[dict]``) via :class:`AbundanceInput`
    and :class:`AbundanceResult`, so the processor is independent of any storage
    format. See the module docstring for the mapping, aggregation and grain.
    """

    def process(self, data: AbundanceInput) -> AbundanceResult:
        """Build the per-feature × per-sample-type abundance table."""
        return self._result_for_field(self._resolve(data), data.sample_type_field)

    def process_fields(
        self, data: AbundanceInput, fields: list[str] | None = None
    ) -> dict[str, AbundanceResult]:
        """Group by several metadata fields at once — ``{field: AbundanceResult}``.

        Runs the single-field collapse (:meth:`process`'s per-field core) once per field
        and keys the results by *field* name (``"ATTRIBUTE_Specie"``), not by group
        value, so per-field tables never collide even when they share a label (e.g.
        ``"Blank"``). The return is **always a dict**, even for one field, so callers
        never branch on the count. (See the module docstring's "Grouping by one field or
        several".)

        ``fields`` is the caller's selection — e.g. from :func:`candidate_fields`:

        * a non-empty list of column names — each validated exactly as in
          :meth:`process` (an unknown one raises :class:`ValueError`); duplicates
          collapse, keeping first-seen order;
        * ``None`` (default) — ``ATTRIBUTE_Sample_Type`` if the metadata carries it,
          else every :func:`candidate_fields` column; no usable column -> empty dict,
          not an error;
        * an **empty** list — a :class:`ValueError` (pass ``None`` for the default).

        ``data.sample_type_field`` is ignored here; ``statistic`` / ``measure`` carry
        through. The feature table is validated and column-scanned once and shared
        across fields (see :meth:`_resolve`), so only the per-field grouping and
        aggregation repeat — not the per-table work. Each per-field result equals
        :meth:`process` for that field: both run the same per-field core over the same
        :class:`_Resolved`, so the two can't diverge.
        """
        resolved = self._resolve(data)
        if fields is None:
            # Reuse the metadata column scan _resolve already did (metadata_columns)
            # rather than walking the metadata for its columns a second time.
            candidates = _candidate_fields(data.metadata, resolved.metadata_columns)
            fields = (
                [_DEFAULT_SAMPLE_TYPE_FIELD]
                if _DEFAULT_SAMPLE_TYPE_FIELD in candidates
                else candidates
            )
        elif not fields:
            raise ValueError(
                "process_fields needs at least one field to group by; pass None for "
                "the default selection (ATTRIBUTE_Sample_Type if present, else every "
                "candidate_fields column)."
            )
        else:
            # De-duplicate, preserving first-seen order (dict as an ordered set), so a
            # caller passing the same field twice gets one entry, not a wasted repeat.
            fields = list(dict.fromkeys(fields))
        return {f: self._result_for_field(resolved, f) for f in fields}

    # -- internal -----------------------------------------------------------

    @staticmethod
    def _resolve(data: AbundanceInput) -> _Resolved:
        """Validate the input and resolve everything independent of the grouping field.

        The field-independent work — validating both tables' record shape (the common
        slip is handing a ``DataFrame``) and scanning the feature table's columns (a
        full MZmine export is >1000 wide) — is done here once, so
        :meth:`process_fields` pays it a single time rather than once per grouping
        field.
        """
        # Validate the input *shape* first — handing a DataFrame where records are
        # expected is the common slip, so report it before the config values.
        _check_records(data.feature_table, "feature_table")
        _check_records(data.metadata, "metadata")
        if data.statistic not in _STATISTICS:
            raise ValueError(
                f"unknown statistic {data.statistic!r}; "
                f"expected one of {', '.join(_STATISTICS)}"
            )
        if data.measure not in _MEASURES:
            raise ValueError(
                f"unknown measure {data.measure!r}; "
                f"expected one of {', '.join(_MEASURES)}"
            )
        # Resolve the id column from the records' own column names *before* building
        # any frame, so a wide export (the full MZmine table is >1000 columns, only a
        # handful of intensities) never materialises the columns the aggregation
        # ignores. _ordered_columns preserves first-seen order, so id precedence and
        # within-group column order are unchanged.
        columns = _ordered_columns(data.feature_table)
        id_col = _first_present(columns, _FEATURE_ID_CANDIDATES)
        # Scan the metadata's columns once here too — not per grouping field inside
        # process_fields — for the exact-match sample_type_field check.
        metadata_columns = _ordered_columns(data.metadata)
        return _Resolved(
            feature_table=data.feature_table,
            metadata=data.metadata,
            statistic=data.statistic,
            measure=data.measure,
            columns=columns,
            id_col=id_col,
            metadata_columns=metadata_columns,
            strict=data.strict,
        )

    def _result_for_field(
        self, resolved: _Resolved, sample_type_field: str
    ) -> AbundanceResult:
        """Collapse the already-resolved feature table for one grouping field.

        The per-field half of :meth:`process`: everything that depends on the chosen
        ``sample_type_field`` (the sample→type mapping, the sample-type groups, the
        projected frame, and the aggregation), over the already-validated,
        already-column-scanned :class:`_Resolved`.
        """
        _require_sample_type_field(resolved.metadata_columns, sample_type_field)
        sample_type = _sample_type_map(resolved.metadata, sample_type_field)
        groups = _column_groups(resolved.columns, sample_type, resolved.measure)
        id_col = resolved.id_col
        if id_col is None or not groups:
            # No way to key features, or no sample column maps to a type: nothing to
            # emit (an empty result rather than a frame of blank-keyed rows). Also
            # covers an empty feature table (no columns at all), and a measure the
            # supplied export doesn't carry (e.g. "height" on the reformatted table).
            # Under strict, a likely misconfiguration (vs. genuinely empty inputs) is
            # raised as a ValueError that explains why rather than returned as empty.
            if resolved.strict:
                _require_nonempty_result(
                    resolved, sample_type_field, sample_type, id_col
                )
            return AbundanceResult()

        # A sample type named "Feature ID" would overwrite the id key when records
        # are built ({"Feature ID": fid, **per-type}); fail loudly before building the
        # frame, don't clobber.
        if "Feature ID" in groups:
            raise ValueError(
                "a sample type is named 'Feature ID', which collides with the"
                " feature-id key in each output record; rename it in the metadata"
                " or choose a different sample_type_field"
            )

        # Keep only the id column and the measure columns that feed a group.
        keep = [id_col, *(col for cols in groups.values() for col in cols)]
        frame = pd.DataFrame(resolved.feature_table, columns=keep, dtype=object)
        sample_types = sorted(groups)
        records = _build_records(
            frame, id_col, groups, sample_types, resolved.statistic, resolved.measure
        )
        return AbundanceResult(abundances=records, sample_types=sample_types)
