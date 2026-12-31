"""Integration tests for AbundanceProcessor against real MZmine + GNPS exports.

Run the processor end-to-end over the committed fixtures, deriving every
expectation from each dataset's own inputs (never hard-coding counts), mirroring
``test_annotation_fixtures.py``. The headline contract checked here is that an
:class:`AbundanceResult` keys on the *same* Feature IDs as the annotation table, so
the two join one-to-one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from conftest import TESTS_DIR, _int_ids
from conftest import load_records as _records
from mf_ai_engine.processors.abundance import (
    AbundanceInput,
    AbundanceProcessor,
    AbundanceResult,
    Measure,
    _sample_of_column,
    candidate_fields,
)
from mf_ai_engine.processors.annotation import AnnotationInput, AnnotationProcessor


@dataclass(frozen=True)
class Dataset:
    """One committed export set: the feature table + metadata + annotation inputs.

    ``feature_table`` is the reformatted GNPS export (``"<sample> Peak area"``
    columns); ``full_feature_table`` is the raw MZmine export
    (``"datafile:<sample>:area"``). ``annotations`` / ``library`` are only used to
    build the annotation table for the join test.

    ``sample_type_field`` is the metadata column to group by — real exports differ
    (batch_0 has no ``ATTRIBUTE_Sample_Type``, so it groups by ``ATTRIBUTE_Specie``),
    so the test registry declares it per batch rather than relying on one default.
    ``filename_field`` is the metadata filename column (case varies: ``filename`` vs
    ``Filename``); the tests derive expectations from the raw file, so they need the
    exact spelling even though the processor itself matches it case-insensitively.
    """

    id: str
    feature_table: str
    metadata: str
    annotations: str
    library: str
    full_feature_table: str
    sample_type_field: str = "ATTRIBUTE_Sample_Type"
    filename_field: str = "filename"
    library_sep: str = "\t"


DATASETS = [
    Dataset(
        id="batch_0",
        feature_table="fixtures/batch_0/gnps_feature_table_reformated.csv",
        metadata="fixtures/batch_0/metadata.csv",
        annotations="fixtures/batch_0/annotations.csv",
        library="fixtures/batch_0/gnps_merged_results.tsv",
        full_feature_table="fixtures/batch_0/mzmine_full_feature_table.csv",
        sample_type_field="ATTRIBUTE_Specie",  # no ATTRIBUTE_Sample_Type in this batch
        filename_field="Filename",             # capital F in this batch
    ),
    Dataset(
        id="batch_1",
        feature_table="fixtures/batch_1/gnps_feature_table_reformated.csv",
        metadata="fixtures/batch_1/metadata.csv",
        annotations="fixtures/batch_1/annotations.csv",
        library="fixtures/batch_1/gnps_merged_results.tsv",
        full_feature_table="fixtures/batch_1/mzmine_full_feature_table.csv",
    ),
    Dataset(
        id="batch_2",
        feature_table="fixtures/batch_2/gnps_feature_table_reformated.csv",
        metadata="fixtures/batch_2/metadata.csv",
        annotations="fixtures/batch_2/annotations.csv",
        library="fixtures/batch_2/gnps_merged_results.tsv",
        full_feature_table="fixtures/batch_2/mzmine_full_feature_table.csv",
    ),
    Dataset(
        id="batch_3",
        feature_table="fixtures/batch_3/gnps_feature_table_reformated.csv",
        metadata="fixtures/batch_3/metadata.csv",
        annotations="fixtures/batch_3/annotations.csv",
        library="fixtures/batch_3/gnps_merged_results.tsv",
        full_feature_table="fixtures/batch_3/mzmine_full_feature_table.csv",
        # defaults apply: has filename + ATTRIBUTE_Sample_Type; adds QC-pool samples.
    ),
]

_FEAT_ID = "row ID"

# ``_records`` (the CSV/TSV loader) and ``TESTS_DIR`` are shared across the
# fixture suites and imported from ``conftest`` at the top of the file.

@pytest.fixture(scope="session", params=DATASETS, ids=[d.id for d in DATASETS])
def ds(request):
    return request.param


@pytest.fixture(scope="session")
def loaded(ds):
    inp = AbundanceInput(
        feature_table=_records(TESTS_DIR / ds.feature_table),
        metadata=_records(TESTS_DIR / ds.metadata),
        sample_type_field=ds.sample_type_field,
    )
    return inp, AbundanceProcessor().process(inp)


@pytest.fixture(scope="session")
def full_records(ds: Dataset):
    """The raw full MZmine export, parsed once per dataset and shared read-only.

    Three tests below feed the full-width export (``datafile:<sample>:<metric>``
    columns), and it is by far the largest committed fixture (tens of MB). Parsing it
    once per dataset — rather than re-reading it in each test, and once per measure in
    the parametrized one — keeps the suite fast. Sharing the one list is safe: the
    processor never mutates its input (pinned by the idempotence tests) and the
    recompute helper copies it into its own frame.
    """
    return _records(TESTS_DIR / ds.full_feature_table)


def _meta_map(ds: Dataset) -> dict[str, str]:
    """``{filename: sample_type}`` from the raw metadata, per this dataset's columns.

    Mirrors the processor independently (first non-blank row per filename wins), so
    the expectation is derived from the files, not from the processor.
    """
    mapping: dict[str, str] = {}
    for row in _records(TESTS_DIR / ds.metadata):
        fn, st = row.get(ds.filename_field), row.get(ds.sample_type_field)
        if isinstance(fn, str) and fn.strip() and isinstance(st, str) and st.strip():
            mapping.setdefault(fn, st)
    return mapping


def _expected_sample_types(ds: Dataset) -> set[str]:
    """Sample types that have at least one matching intensity column, from raw files."""
    mapping = _meta_map(ds)
    ft_cols = pd.read_csv(TESTS_DIR / ds.feature_table, nrows=0).columns
    present = set()
    for col in ft_cols:
        sample = _sample_of_column(col)
        if sample in mapping:
            present.add(mapping[sample])
    return present


def _recompute(
    ds: Dataset,
    result: Any,
    records: list[dict],
    *,
    measure: str = "area",
    id_col: str = _FEAT_ID,
):
    """Yield ``(row, sample_type, raw_cells)`` for a sampled set of features.

    Shared scaffold for the mean / count / max / detection-rate checks. Rebuilds the
    ``{sample_type: [columns]}`` grouping from the raw files (independent of the
    processor), finds each sampled feature's first row, and yields that feature ×
    group's raw cell Series. Each test applies its own reducer and compares to result.
    """
    meta_map = _meta_map(ds)
    ft = pd.DataFrame(records)
    groups: dict[str, list[str]] = {}
    for col in ft.columns:
        sample = _sample_of_column(col, measure)
        if sample in meta_map:
            groups.setdefault(meta_map[sample], []).append(col)
    ids = pd.to_numeric(ft[id_col], errors="coerce")
    sample_rows = result.abundances[:: max(1, len(result.abundances) // 30)]
    for row in sample_rows:
        pos = ids[ids == row["Feature ID"]].index[0]  # first raw row for this id
        for st in result.sample_types:
            yield row, st, ft.loc[pos, groups[st]]


def test_fixtures_are_consumable_and_nonempty(loaded) -> None:
    _inp, result = loaded
    assert result.abundances
    assert all(isinstance(r, dict) for r in result.abundances)
    assert result.sample_types


def test_every_row_is_feature_id_plus_the_sample_types(loaded) -> None:
    # No matter which samples a dataset carries, every row has exactly
    # ["Feature ID", *sample_types] in order.
    _inp, result = loaded
    expected_keys = ["Feature ID", *result.sample_types]
    for row in result.abundances:
        assert list(row.keys()) == expected_keys


def test_sample_types_match_the_metadata(ds: Dataset, loaded) -> None:
    # The output columns are exactly the metadata sample types that have a matching
    # intensity column — derived independently from the raw files.
    _inp, result = loaded
    assert set(result.sample_types) == _expected_sample_types(ds)
    assert result.sample_types == sorted(result.sample_types)


def test_row_count_is_the_feature_table_feature_count(loaded) -> None:
    # One abundance row per (canonical, non-blank) feature id in the feature table.
    inp, result = loaded
    expected = _int_ids(inp.feature_table, _FEAT_ID)
    got = {r["Feature ID"] for r in result.abundances}
    assert got == expected


def test_feature_ids_are_ints_sorted_ascending(loaded) -> None:
    _inp, result = loaded
    ids = [r["Feature ID"] for r in result.abundances]
    assert all(isinstance(i, int) for i in ids)
    assert ids == sorted(ids)


def test_values_are_float_or_none(ds: Dataset, loaded) -> None:
    # Every sample-type cell is a plain float or None — never a numpy scalar or NaN.
    _inp, result = loaded
    for row in result.abundances:
        for st in result.sample_types:
            val = row[st]
            assert val is None or (isinstance(val, float) and np.isfinite(val)), (
                ds.id, st, val
            )


def test_mean_matches_independently_recomputed_values(ds: Dataset, loaded) -> None:
    # The headline passthrough check: recompute the mean straight from the raw files
    # and compare, for a sample of features and sample types.
    inp, result = loaded
    for row, st, cells in _recompute(ds, result, inp.feature_table):
        vals = pd.to_numeric(cells, errors="coerce")
        vals = vals[np.isfinite(vals)]
        fid, got = row["Feature ID"], row[st]
        if len(vals) == 0:
            assert got is None, (ds.id, st, fid)
        else:
            assert got == pytest.approx(float(vals.mean())), (ds.id, st, fid)


def test_count_matches_the_number_of_finite_cells_per_group(
    ds: Dataset, loaded
) -> None:
    # A second statistic on real data: `count` must equal the number of finite
    # (non-blank, non-±inf) cells in the group, and an all-missing group yields 0.0
    # (not None, unlike the other statistics).
    inp, _mean_result = loaded
    result = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=inp.feature_table,
            metadata=inp.metadata,
            sample_type_field=ds.sample_type_field,
            statistic="count",
        )
    )
    for row, st, cells in _recompute(ds, result, inp.feature_table):
        expected = float(np.isfinite(pd.to_numeric(cells, errors="coerce")).sum())
        fid, got = row["Feature ID"], row[st]
        assert got == pytest.approx(expected), (ds.id, st, fid)
        assert isinstance(got, float)  # count is a float too, for a uniform column


def test_max_matches_independently_recomputed_values(ds: Dataset, loaded) -> None:
    # A third statistic recomputed from raw: `max` of the finite (non-blank, non-±inf)
    # cells per group; an all-missing group yields None (like mean, unlike count's 0.0).
    inp, _mean_result = loaded
    result = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=inp.feature_table,
            metadata=inp.metadata,
            sample_type_field=ds.sample_type_field,
            statistic="max",
        )
    )
    for row, st, cells in _recompute(ds, result, inp.feature_table):
        vals = pd.to_numeric(cells, errors="coerce")
        vals = vals[np.isfinite(vals)]
        fid, got = row["Feature ID"], row[st]
        if len(vals) == 0:
            assert got is None, (ds.id, st, fid)
        else:
            assert got == pytest.approx(float(vals.max())), (ds.id, st, fid)


def test_detection_rate_matches_recomputed_from_feature_state(
    ds: Dataset, full_records
) -> None:
    # measure="detection_rate" on the full MZmine export: recompute the DETECTED
    # fraction from the raw per-sample feature_state columns. The full export keys on
    # 'id' (not 'row ID') and names states "datafile:<sample>:feature_state".
    result = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=full_records,
            metadata=_records(TESTS_DIR / ds.metadata),
            sample_type_field=ds.sample_type_field,
            measure="detection_rate",
        )
    )
    assert result.sample_types  # the full export carries per-sample feature_state
    for row, st, cells in _recompute(
        ds, result, full_records, measure="detection_rate", id_col="id"
    ):
        states = [
            str(v).strip().upper() for v in cells if pd.notna(v) and str(v).strip()
        ]
        fid, got = row["Feature ID"], row[st]
        if not states:
            assert got is None, (ds.id, st, fid)
        else:
            exp = sum(s == "DETECTED" for s in states) / len(states)
            assert got == pytest.approx(exp), (ds.id, st, fid)
            assert 0.0 <= got <= 1.0


@pytest.mark.parametrize(
    "measure",
    ["charge", "fragment_scans", "rt_ms2_apex_distance",
     "intensity_range:max", "mz_range:min", "rt_range:max"],
)
def test_new_measures_mean_matches_recompute_from_full_export(
    ds: Dataset, measure: Measure, full_records
) -> None:
    # The new per-sample measures aggregate their own datafile:<s>:<metric> columns
    # from the full MZmine export exactly like area does: recompute the mean straight
    # from the raw file and compare, for a sample of features and sample types. Covers
    # single-segment metrics and the nested range metrics (which keep their colon, e.g.
    # "mz_range:min"); the full export keys on 'id', not 'row ID'.
    result = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=full_records,
            metadata=_records(TESTS_DIR / ds.metadata),
            sample_type_field=ds.sample_type_field,
            measure=measure,
        )
    )
    assert result.sample_types  # the full export carries these per-sample metrics
    for row, st, cells in _recompute(
        ds, result, full_records, measure=measure, id_col="id"
    ):
        vals = pd.to_numeric(cells, errors="coerce")
        vals = vals[np.isfinite(vals)]
        fid, got = row["Feature ID"], row[st]
        if len(vals) == 0:
            assert got is None, (ds.id, measure, st, fid)
        else:
            assert got == pytest.approx(float(vals.mean())), (ds.id, measure, st, fid)


def test_full_width_export_is_processed_with_the_same_grouping(
    ds: Dataset, loaded, full_records
) -> None:
    # The full MZmine export names intensities "datafile:<sample>:area" instead of
    # "<sample> Peak area". Feeding it must be *structurally* equivalent: the same
    # sample-type columns are discovered (both conventions resolve to the same
    # sample filenames and thus the same metadata groups), each row is
    # Feature ID + those types, and every value is a float/None. The *numbers* are
    # NOT asserted equal — the two exports are different renderings of the same run
    # (the full export rounds areas and writes NaN where the reformatted writes 0),
    # so they are genuinely different inputs, not two encodings of identical data.
    inp_reformatted, result_reformatted = loaded
    full_inp = AbundanceInput(
        feature_table=full_records,
        metadata=inp_reformatted.metadata,
        sample_type_field=ds.sample_type_field,
    )
    result_full = AbundanceProcessor().process(full_inp)
    # The two exports may carry different sample *sets* (the full export can omit
    # samples the reformatted one keeps), so the full export's sample types are a
    # non-empty subset of the reformatted one's — not necessarily equal.
    assert set(result_full.sample_types)
    assert set(result_full.sample_types) <= set(result_reformatted.sample_types)
    assert result_full.abundances
    expected_keys = ["Feature ID", *result_full.sample_types]
    for row in result_full.abundances:
        assert list(row.keys()) == expected_keys
        for st in result_full.sample_types:
            val = row[st]
            assert val is None or (isinstance(val, float) and np.isfinite(val))
    # The two tables describe the same run, so they share the bulk of their features.
    assert set(result_full.by_id) & set(result_reformatted.by_id)


def test_abundances_join_cleanly_with_annotations(ds: Dataset, loaded) -> None:
    # The whole reason the two processors share _canonical_id: where an annotated
    # feature also has abundances, the Feature IDs match *exactly* (same int value
    # and type), so a dict join needs no coercion. The abundance table is the
    # feature table's features, which is a superset of the annotated ones EXCEPT for
    # GNPS-only features (annotated via the library but absent from the feature
    # table) — those legitimately have no abundance row. So the join is a clean
    # left-join from annotations, with the only misses being GNPS-only features.
    _inp, abundance = loaded
    ann_inp = AnnotationInput(
        annotations=_records(TESTS_DIR / ds.annotations),
        feature_table=_records(TESTS_DIR / ds.feature_table),
        library=_records(TESTS_DIR / ds.library, sep=ds.library_sep),
    )
    ann_rows = AnnotationProcessor().process(ann_inp).annotations
    ann_ids = {r["Feature ID"] for r in ann_rows}
    abundance_ids = set(abundance.by_id)

    # Feature-table ids (what the abundance table is built from), derived from raw.
    ft_ids = _int_ids(_inp.feature_table, _FEAT_ID)

    # Every matched id is an int and lines up by value — no type coercion needed.
    matched = ann_ids & abundance_ids
    assert matched
    assert all(isinstance(fid, int) for fid in matched)
    # An annotated feature has an abundance row iff it is in the feature table; the
    # only annotated features without one are exactly those absent from it.
    assert (ann_ids & ft_ids) == matched
    assert (ann_ids - abundance_ids) == (ann_ids - ft_ids)


# ---------------------------------------------------------------------------
# candidate_fields + process_fields over the real exports
# ---------------------------------------------------------------------------


def _nonblank(value: object) -> bool:
    """Mirror ``_as_label``'s non-blank test independently: not NaN/None, not blank."""
    return bool(pd.notna(value)) and str(value).strip() != ""


def _expected_candidate_fields(ds: Dataset) -> list[str]:
    """Candidate grouping columns recomputed straight from the raw metadata: drop the
    filename column (case-insensitive), unnamed columns, and columns with no non-blank
    value — preserving header order. Derived from the file, not the processor."""
    rows = _records(TESTS_DIR / ds.metadata)
    cols = list(rows[0].keys()) if rows else []
    out: list[str] = []
    for c in cols:
        name = c if isinstance(c, str) else ""
        if name.strip() == "" or name.lower() == "filename":
            continue
        if any(_nonblank(r.get(c)) for r in rows):
            out.append(c)
    return out


def test_candidate_fields_matches_independently_recomputed(ds: Dataset) -> None:
    meta = _records(TESTS_DIR / ds.metadata)
    assert candidate_fields(meta) == _expected_candidate_fields(ds)


def test_candidate_fields_per_batch_specifics(ds: Dataset) -> None:
    # The filename column is never offered, whatever its case; and each batch's known
    # quirk is handled. (load_records reads via pandas, which renames a blank header to
    # "Unnamed: N", so batch_2's empty column is dropped by the all-blank rule rather
    # than the unnamed-header rule — that rule is covered by the hand-built unit tests.)
    fields = candidate_fields(_records(TESTS_DIR / ds.metadata))
    assert all(f.lower() != "filename" for f in fields)
    if ds.id == "batch_0":
        assert "ATTRIBUTE_Sample_Type" not in fields  # this batch simply lacks it
        assert {"ATTRIBUTE_Specie", "mzmine_sample_type"} <= set(fields)
    elif ds.id == "batch_1":
        assert "ATTRIBUTE_Batch" not in fields  # entirely blank -> skipped
        assert fields == ["ATTRIBUTE_Sample_Type"]
    elif ds.id == "batch_2":
        assert "Unnamed: 2" not in fields  # empty trailing column -> skipped
        assert fields == ["ATTRIBUTE_Sample_Type"]
    elif ds.id == "batch_3":
        assert "ATTRIBUTE_Sample_Type" in fields  # present here (unlike batch_0)
        assert fields == [
            "ATTRIBUTE_Specie", "ATTRIBUTE_Sample_Type", "ATTRIBUTE_replica",
            "ATTRIBUTE_Organ", "mzmine_sample_type", "run_date",
            "ATTRIBUTE_Combination", "ATTRIBUTE_Grupo", "ATTRIBUTE_Genus",
        ]


def test_process_fields_default_selection(loaded) -> None:
    # None -> ATTRIBUTE_Sample_Type alone when present (batch_1/2), else every
    # candidate column (batch_0, which has no ATTRIBUTE_Sample_Type).
    inp, _result = loaded
    grouped = AbundanceProcessor().process_fields(inp)
    cands = candidate_fields(inp.metadata)
    if "ATTRIBUTE_Sample_Type" in cands:
        assert set(grouped) == {"ATTRIBUTE_Sample_Type"}
    else:
        assert set(grouped) == set(cands)
    assert all(isinstance(r, AbundanceResult) for r in grouped.values())


def test_process_fields_all_candidates_match_process_per_field(loaded) -> None:
    # Grouping by every candidate returns one entry per field, in order, and each
    # equals the single-field process() for that field — the delegation contract, so
    # the multi-field path can never drift from the single-field one.
    inp, _result = loaded
    proc = AbundanceProcessor()
    cands = candidate_fields(inp.metadata)
    grouped = proc.process_fields(inp, cands)
    assert list(grouped) == cands
    for field_name in cands:
        assert grouped[field_name] == proc.process(
            replace(inp, sample_type_field=field_name)
        )


def test_process_fields_single_field_is_a_dict(loaded) -> None:
    inp, _result = loaded
    one = candidate_fields(inp.metadata)[0]
    grouped = AbundanceProcessor().process_fields(inp, [one])
    assert set(grouped) == {one}
    assert isinstance(grouped[one], AbundanceResult)
