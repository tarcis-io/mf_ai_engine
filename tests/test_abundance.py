"""Tests for AbundanceProcessor — per-feature × per-sample-type abundances."""

from __future__ import annotations

import time
import warnings
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from mf_ai_engine import Processor
from mf_ai_engine.processors import annotation as _annotation_module
from mf_ai_engine.processors._ids import _FEATURE_TABLE_ID_CANDIDATES
from mf_ai_engine.processors.abundance import (
    _FEATURE_ID_CANDIDATES,
    AbundanceInput,
    AbundanceProcessor,
    AbundanceResult,
    Measure,
    Statistic,
    _as_label,
    _detected_flag,
    _filename,
    _sample_of_column,
    candidate_fields,
)
from mf_ai_engine.processors.annotation import AnnotationInput, AnnotationProcessor


def _simple_input(statistic: str = "mean") -> AbundanceInput:
    # Two features; three samples in two groups (G: A,B ; H: C). Group G has a
    # replicate so the statistic is exercised; group H is a single sample.
    return AbundanceInput(
        feature_table=[
            {"row ID": 1, "A.mzXML Peak area": 100.0, "B.mzXML Peak area": 300.0,
             "C.mzXML Peak area": 50.0},
            {"row ID": 2, "A.mzXML Peak area": 0.0, "B.mzXML Peak area": 0.0,
             "C.mzXML Peak area": 10.0},
        ],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "H"},
        ],
        # Cast: the helper takes a plain str (so tests can pass an invalid value
        # like "average" to exercise the runtime guard); the field type is Statistic.
        statistic=cast(Statistic, statistic),
    )


def test_abundance_processor_is_a_processor():
    assert issubclass(AbundanceProcessor, Processor)


def test_abundance_processor_inherits_name_from_base():
    # No __init__, so it inherits the base Processor's optional name (defaulting to
    # the class name). Lock the public behavior in.
    assert AbundanceProcessor().name == "AbundanceProcessor"
    assert AbundanceProcessor(name="quant-step").name == "quant-step"


def test_process_returns_abundance_result():
    result = AbundanceProcessor().process(_simple_input())
    assert isinstance(result, AbundanceResult)
    assert isinstance(result.abundances, list)
    assert all(isinstance(r, dict) for r in result.abundances)
    assert result.sample_types == ["G", "H"]


def test_every_row_is_feature_id_plus_the_sample_types():
    # Each record is exactly {Feature ID, <each sample type>} — in sample_types order.
    result = AbundanceProcessor().process(_simple_input())
    for row in result.abundances:
        assert list(row.keys()) == ["Feature ID", "G", "H"]


def test_mean_is_the_default_statistic():
    # G = mean(100, 300) = 200; H = the single value 50.
    by_id = AbundanceProcessor().process(_simple_input()).by_id
    assert by_id[1]["G"] == pytest.approx(200.0)
    assert by_id[1]["H"] == pytest.approx(50.0)


def test_zero_is_a_real_value_in_the_statistic():
    # Feature 2's group G is [0.0, 0.0] -> mean 0.0 (zeros count, not dropped), and
    # group H is [10.0]. A zero is a measurement, not a blank.
    by_id = AbundanceProcessor().process(_simple_input()).by_id
    assert by_id[2]["G"] == pytest.approx(0.0)
    assert by_id[2]["H"] == pytest.approx(10.0)


@pytest.mark.parametrize(
    "statistic, expected_g",
    [
        ("mean", 200.0),
        ("sum", 400.0),
        ("max", 300.0),
        ("min", 100.0),
        ("median", 200.0),
        ("count", 2.0),
    ],
)
def test_each_statistic(statistic, expected_g):
    # Group G of feature 1 is [100, 300]; check every supported reducer.
    by_id = AbundanceProcessor().process(_simple_input(statistic)).by_id
    assert by_id[1]["G"] == pytest.approx(expected_g)


def test_unknown_statistic_raises():
    with pytest.raises(ValueError, match="unknown statistic"):
        AbundanceProcessor().process(_simple_input(statistic="average"))


def test_unknown_measure_raises():
    # measure, like statistic, is validated; a bad value names itself in the error.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 1.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        measure=cast(Measure, "intensity"),  # not a supported measure
    )
    with pytest.raises(ValueError, match="unknown measure 'intensity'"):
        AbundanceProcessor().process(inp)


def test_statistic_reducers_cover_exactly_the_public_statistics():
    # C1: statistics dispatch through an explicit reducer table, not getattr on the
    # statistic name — so an unexpected value is a clean KeyError, never an arbitrary
    # DataFrame method. Pin that the table's keys are exactly the public Statistic
    # members, so the type and the runtime dispatch can't silently drift (mirrors the
    # annotation side's derived-schema guards). test_each_statistic covers that each
    # reducer computes the right number.
    from mf_ai_engine.processors.abundance import _STATISTIC_REDUCERS, _STATISTICS

    assert set(_STATISTIC_REDUCERS) == set(_STATISTICS)
    assert all(callable(reducer) for reducer in _STATISTIC_REDUCERS.values())


def test_sample_of_column_selects_by_measure():
    # The full export carries every metric as datafile:<sample>:<metric>; the column
    # resolves to a sample only for the *active* measure. detection_rate reads the
    # per-sample feature_state. The reformatted "<sample> Peak area" is area-only.
    assert _sample_of_column("datafile:C1.mzXML:height", "height") == "C1.mzXML"
    assert _sample_of_column("datafile:C1.mzXML:rt", "rt") == "C1.mzXML"
    assert (
        _sample_of_column("datafile:C1.mzXML:feature_state", "detection_rate")
        == "C1.mzXML"
    )
    # a column for a different metric is ignored for the active measure
    assert _sample_of_column("datafile:C1.mzXML:area", "height") is None
    assert _sample_of_column("datafile:C1.mzXML:height", "area") is None
    # the reformatted convention is area-only (no "<sample> Peak height")
    assert _sample_of_column("C1.mzXML Peak area", "area") == "C1.mzXML"
    assert _sample_of_column("C1.mzXML Peak area", "height") is None
    # degenerate empty sample name is not a column
    assert _sample_of_column("datafile::height", "height") is None


@pytest.mark.parametrize(
    "measure",
    ["height", "mz", "rt", "fwhm", "asymmetry_factor", "tailing_factor",
     "charge", "isotopes", "fragment_scans", "rt_ms2_apex_distance",
     "intensity_range:min", "intensity_range:max", "mz_range:min", "mz_range:max",
     "rt_range:min", "rt_range:max"],
)
def test_each_numeric_measure_aggregates_from_full_export(measure):
    # Every numeric measure aggregates its own datafile:<s>:<metric> columns the same
    # way area does. Group G = [4, 6] -> mean 5. (These metrics live only in the full
    # MZmine export.)
    inp = AbundanceInput(
        feature_table=[{"id": 1, f"datafile:A.mzXML:{measure}": 4.0,
                        f"datafile:B.mzXML:{measure}": 6.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        measure=measure,
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(5.0)


def test_measure_height_ignores_the_area_column():
    # With measure="height" only the :height columns feed the group; a :area column on
    # the same feature is ignored (not mixed in). Group G heights [10, 30] -> 20.
    inp = AbundanceInput(
        feature_table=[{"id": 1, "datafile:A.mzXML:height": 10.0,
                        "datafile:B.mzXML:height": 30.0,
                        "datafile:A.mzXML:area": 999.0}],  # ignored for height
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        measure="height",
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(20.0)


@pytest.mark.parametrize(
    "measure", ["height", "detection_rate", "charge", "mz_range:max"]
)
def test_non_area_measure_on_reformatted_export_is_empty(measure):
    # The reformatted GNPS export carries only "<sample> Peak area"; any measure that
    # lives solely in the full MZmine export — e.g. height, or detection_rate's
    # per-sample feature_state — finds no matching columns there, so the result is
    # empty (not an error).
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        measure=measure,
    )
    result = AbundanceProcessor().process(inp)
    assert result.abundances == []
    assert result.sample_types == []


def test_detected_flag_classifies_feature_states():
    # DETECTED -> 1.0; ESTIMATED (gap-filled) and UNKNOWN (absent) -> 0.0; a blank or
    # missing cell -> NaN (excluded from the denominator). Matching is case-insensitive.
    assert _detected_flag("DETECTED") == 1.0
    assert _detected_flag("detected") == 1.0
    assert _detected_flag("ESTIMATED") == 0.0
    assert _detected_flag("UNKNOWN") == 0.0
    assert np.isnan(_detected_flag(""))
    assert np.isnan(_detected_flag(None))


def test_detection_rate_reports_detected_fraction():
    # detection_rate reads each sample's feature_state and reports the fraction
    # DETECTED per group. Group G: 2 DETECTED, 1 ESTIMATED, 1 UNKNOWN of 4 -> 0.5.
    # ESTIMATED/gap-filled and UNKNOWN/absent both count as not detected, and the
    # absent sample stays in the denominator (the point of detection rate).
    inp = AbundanceInput(
        feature_table=[{"id": 1,
                        "datafile:A.mzXML:feature_state": "DETECTED",
                        "datafile:B.mzXML:feature_state": "DETECTED",
                        "datafile:C.mzXML:feature_state": "ESTIMATED",
                        "datafile:D.mzXML:feature_state": "UNKNOWN"}],
        metadata=[{"filename": f"{s}.mzXML", "ATTRIBUTE_Sample_Type": "G"}
                  for s in "ABCD"],
        measure="detection_rate",
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(0.5)


def test_detection_rate_ignores_statistic_and_all_blank_group_is_none():
    # detection_rate is its own computation, so `statistic` is ignored (sum would
    # otherwise change the number). A feature whose group carries only blank states
    # has no sample with a state -> None.
    ft = [{"id": 1, "datafile:A.mzXML:feature_state": "DETECTED",
           "datafile:B.mzXML:feature_state": "UNKNOWN"},
          {"id": 2, "datafile:A.mzXML:feature_state": "",
           "datafile:B.mzXML:feature_state": ""}]
    meta = [{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}]
    by_mean = AbundanceProcessor().process(
        AbundanceInput(feature_table=ft, metadata=meta,
                       measure="detection_rate", statistic="mean")).by_id
    by_sum = AbundanceProcessor().process(
        AbundanceInput(feature_table=ft, metadata=meta,
                       measure="detection_rate", statistic="sum")).by_id
    assert by_mean[1]["G"] == pytest.approx(0.5)   # 1 DETECTED of 2
    assert by_sum[1]["G"] == pytest.approx(0.5)    # statistic ignored -> identical
    assert by_mean[2]["G"] is None                 # all-blank states -> None


def test_unknown_sample_type_field_raises_listing_available_columns():
    # sample_type_field is matched exactly, so a typo (or a field this batch simply
    # doesn't carry) would otherwise map nothing and return a silently empty result,
    # indistinguishable from genuinely empty inputs. It must instead raise, naming the
    # bad field and listing the columns that ARE present so the caller can fix it.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G",
                   "ATTRIBUTE_Batch": "b1"}],
        sample_type_field="ATTRIBUTE_SampleTyp",  # typo
    )
    with pytest.raises(ValueError, match="sample_type_field 'ATTRIBUTE_SampleTyp'"):
        AbundanceProcessor().process(inp)
    # The message lists the available columns (so the fix is obvious from the error).
    with pytest.raises(ValueError, match="ATTRIBUTE_Sample_Type"):
        AbundanceProcessor().process(inp)


def test_sample_type_field_absent_from_a_ragged_metadata_still_raises():
    # The "present?" check unions keys across all metadata rows, so a field carried by
    # no row raises even when the rows are ragged (different columns each). Here no row
    # has the requested field, though between them they carry several others.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Group": "H"},
        ],
        sample_type_field="ATTRIBUTE_Genus",  # in neither row
    )
    with pytest.raises(ValueError, match="sample_type_field 'ATTRIBUTE_Genus'"):
        AbundanceProcessor().process(inp)


def test_empty_metadata_does_not_trigger_the_unknown_field_error():
    # The field check fires only when metadata HAS columns. Genuinely empty inputs
    # (no metadata rows, or only empty rows) are the legitimate empty-result case and
    # must stay a quiet empty result — not be turned into a spurious "field not found"
    # error just because the default field happens to be absent from zero columns.
    empty_cases: list[list[dict[str, Any]]] = [[], [{}]]
    for metadata in empty_cases:
        result = AbundanceProcessor().process(
            AbundanceInput(
                feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
                metadata=metadata,
            )
        )
        assert result.abundances == []
        assert result.sample_types == []


def test_sample_type_field_present_but_matching_nothing_is_not_an_error():
    # The error is specifically about the field being ABSENT. A field that is present
    # but whose values never line up with an intensity column (so no group forms) is a
    # legitimate empty result, not a misconfiguration — here the one sample type has no
    # matching "<sample> Peak area" column. This keeps the error narrow: it flags a
    # wrong field name, not an ordinary no-overlap outcome.
    result = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
            metadata=[{"filename": "ORPHAN.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        )
    )
    assert result.abundances == []
    assert result.sample_types == []


# ---------------------------------------------------------------------------
# strict=True — surface *why* an otherwise-empty result is empty
# ---------------------------------------------------------------------------


def test_strict_raises_when_measure_absent_from_export():
    # The headline strict case: requesting a measure the supplied export doesn't carry
    # (height on the reformatted GNPS table, which is area-only) yields an empty result
    # by default — but strict turns it into a ValueError naming the measure, so a caller
    # can tell "wrong measure for this export" from "genuinely nothing matched".
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        measure="height",
        strict=True,
    )
    with pytest.raises(ValueError, match="height"):
        AbundanceProcessor().process(inp)
    # Default (strict unset) stays a quiet empty result, not an error.
    assert AbundanceProcessor().process(replace(inp, strict=False)).abundances == []


def test_strict_raises_when_samples_do_not_map():
    # A measure the export DOES carry (area), but no metadata filename matches a sample
    # column, so no group forms. strict raises and reports the counts (here 1 matching
    # sample column and 1 mapped metadata sample that don't line up) — the signal the
    # bare [] can't give; the default still returns an empty result.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "ORPHAN.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        strict=True,
    )
    with pytest.raises(ValueError, match="none lined up"):
        AbundanceProcessor().process(inp)
    assert AbundanceProcessor().process(replace(inp, strict=False)).abundances == []


def test_strict_raises_when_no_feature_id_column():
    # No recognised feature-id column at all: nothing to key features on, so the result
    # is empty. strict turns that into a ValueError naming the id candidates.
    inp = AbundanceInput(
        feature_table=[{"A.mzXML Peak area": 10.0}],  # no row ID / id / featureID
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        strict=True,
    )
    with pytest.raises(ValueError, match="no recognised feature-id column"):
        AbundanceProcessor().process(inp)


def test_strict_is_quiet_on_genuinely_empty_inputs():
    # strict only fires on a likely misconfiguration — not on genuinely empty inputs,
    # which stay a quiet empty result (mirrors _require_sample_type_field leaving empty
    # metadata alone). Both an empty feature table and empty metadata are checked.
    empty_feature_table = AbundanceInput(
        feature_table=[],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        strict=True,
    )
    empty_metadata = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[],
        strict=True,
    )
    for inp in (empty_feature_table, empty_metadata):
        result = AbundanceProcessor().process(inp)
        assert result.abundances == []
        assert result.sample_types == []


def test_metadata_with_no_filename_column_anywhere_yields_empty():
    # Distinct from test_metadata_row_without_a_filename_column_is_dropped (which mixes
    # rows with and without one): here NO metadata row carries a filename column at all,
    # so the filename->type map is empty and no group can form. sample_type_field IS
    # present (so _require_sample_type_field doesn't fire) — this is the "valid field,
    # nothing to map" path, a quiet empty result rather than an error.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"ATTRIBUTE_Sample_Type": "G"},
            {"ATTRIBUTE_Sample_Type": "H"},
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.abundances == []
    assert result.sample_types == []


def test_blank_cells_are_excluded_but_zero_is_not():
    # Within a group, a blank/non-numeric cell is "not measured" and excluded; a zero
    # is kept. Group G = [blank, 0.0, 600.0] -> mean over the measured [0, 600] = 300.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": None,
                        "B.mzXML Peak area": 0.0, "C.mzXML Peak area": 600.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(300.0)


def test_all_blank_group_is_none_but_count_is_zero():
    # A group in which every value for a feature is blank yields None for mean/sum/...
    # but 0.0 for count (zero things measured, not "a missing count").
    ft = [{"row ID": 1, "A.mzXML Peak area": None, "B.mzXML Peak area": None}]
    meta = [
        {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
    ]
    assert AbundanceProcessor().process(
        AbundanceInput(feature_table=ft, metadata=meta)
    ).by_id[1]["G"] is None
    assert AbundanceProcessor().process(
        AbundanceInput(feature_table=ft, metadata=meta, statistic="count")
    ).by_id[1]["G"] == pytest.approx(0.0)


def test_values_are_float_or_none():
    # Every non-id cell is a plain float or None — never a numpy scalar, int or NaN.
    row = AbundanceProcessor().process(_simple_input()).abundances[0]
    for key, value in row.items():
        if key == "Feature ID":
            continue
        assert value is None or isinstance(value, float)


def test_full_mzmine_export_column_format_is_recognised():
    # The full MZmine export names intensities "datafile:<sample>:area" instead of
    # "<sample> Peak area"; both must be recognised.
    inp = AbundanceInput(
        feature_table=[{"id": 5, "datafile:X.mzXML:area": 10.0,
                        "datafile:Y.mzXML:area": 30.0}],
        metadata=[
            {"filename": "X.mzXML", "ATTRIBUTE_Sample_Type": "Q"},
            {"filename": "Y.mzXML", "ATTRIBUTE_Sample_Type": "Q"},
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["Q"]
    assert result.by_id[5]["Q"] == pytest.approx(20.0)


def test_sample_of_column_recognises_both_formats_and_rejects_others():
    assert _sample_of_column("C1.mzXML Peak area") == "C1.mzXML"
    assert _sample_of_column("datafile:C1.mzXML:area") == "C1.mzXML"
    # Non-intensity columns return None and are ignored by the processor.
    assert _sample_of_column("row m/z") is None
    assert _sample_of_column("row ID") is None
    # Degenerate forms with an empty sample name are not intensity columns.
    assert _sample_of_column(" Peak area") is None
    assert _sample_of_column("datafile::area") is None


def test_non_intensity_columns_are_ignored():
    # m/z, RT, taxonomy etc. carry no sample and must never become a group, even if
    # a stray metadata row shares their text.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "row m/z": 300.0, "row retention time": 5.0,
                        "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(10.0)


def test_sample_column_without_metadata_is_skipped():
    # A sample intensity column whose sample has no metadata row contributes to no
    # group (it is not an error, and it does not create a blank group).
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "ORPHAN.mzXML Peak area": 999.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(10.0)  # ORPHAN excluded


def test_metadata_row_without_a_column_simply_does_not_appear():
    # A metadata file that has no intensity column yields no group (nothing to
    # aggregate), without error.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "GHOST.mzXML", "ATTRIBUTE_Sample_Type": "Z"},  # no column
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]  # Z never appears
    assert "Z" not in result.by_id[1]


def test_metadata_is_deduplicated_first_row_wins():
    # Metadata carries occasional duplicate filenames; the first row's sample type
    # wins, matching how the sources are deduped elsewhere.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "FIRST"},
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "SECOND"},  # ignored
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["FIRST"]


def test_duplicate_filename_first_row_blank_uses_next_nonblank():
    # Dedup keeps the first *usable* row per filename, not merely the first row: a
    # row with a blank sample type is skipped (not a usable mapping), so a later
    # non-blank row for the same filename supplies the mapping. Pins the order of
    # the blank-skip and the first-wins setdefault in _sample_type_map — reversing
    # them would strand the filename on its blank first row and drop the sample.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "   "},  # blank -> skip
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},    # used
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(10.0)


def test_many_samples_map_to_one_sample_type():
    # Several files sharing a sample type are pooled into one group and aggregated
    # together (mean of all their per-sample values).
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 20.0, "C.mzXML Peak area": 60.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(30.0)


def test_blank_filename_or_sample_type_metadata_rows_are_dropped():
    # A metadata row with a blank/missing filename or blank sample type is not a
    # usable mapping and is skipped.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 20.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "", "ATTRIBUTE_Sample_Type": "X"},          # blank filename
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "   "},  # blank type
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]  # only A mapped


def test_sample_type_field_is_configurable():
    # Grouping can be driven by any ATTRIBUTE_* column, not just Sample_Type.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "sa",
             "ATTRIBUTE_Batch": "b1"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "sb",
             "ATTRIBUTE_Batch": "b1"},
        ],
        sample_type_field="ATTRIBUTE_Batch",
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["b1"]               # grouped by batch, not type
    assert result.by_id[1]["b1"] == pytest.approx(20.0)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("G", "G"),
        ("  G  ", "  G  "),   # non-blank text kept verbatim (incl. surrounding space)
        (1, "1"),             # int label -> its text form
        (1.0, "1"),           # integer-valued float drops the ".0"
        (1.5, "1.5"),         # non-integer float
        (np.int64(3), "3"),   # numpy scalar (what pandas hands back)
        ("", None),           # blank / whitespace / missing -> not a usable label
        ("   ", None),
        (None, None),
        (float("nan"), None),
    ],
)
def test_as_label_normalises_metadata_cells(value, expected):
    # _as_label renders any metadata cell as a non-blank text label (or None),
    # so a numeric group key / filename groups as text instead of being dropped.
    assert _as_label(value) == expected


def test_numeric_sample_type_is_grouped_not_dropped():
    # Regression: a grouping column whose cells are numbers (e.g. ATTRIBUTE_Batch
    # stored as ints, exactly what pd.read_csv(...).to_dict("records") yields) must
    # group as the text label "1" — NOT be silently dropped into an empty result.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Batch": 1},
            {"filename": "B.mzXML", "ATTRIBUTE_Batch": 1},
        ],
        sample_type_field="ATTRIBUTE_Batch",
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["1"]                     # numeric label -> "1"
    assert result.by_id[1]["1"] == pytest.approx(20.0)


def test_sample_type_named_feature_id_raises():
    # A sample-type label literally equal to "Feature ID" would overwrite the id key
    # in each output record ({"Feature ID": fid, **per-type}). It can't arise from a
    # real group value, so it must fail loudly rather than silently clobber the id.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "Feature ID"}],
    )
    with pytest.raises(ValueError, match="Feature ID"):
        AbundanceProcessor().process(inp)


def test_numeric_filename_is_matched_not_dropped():
    # Symmetric with the sample-type case: a numeric filename cell (and the matching
    # numeric sample name embedded in the intensity column) still maps its sample.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "100 Peak area": 10.0}],
        metadata=[{"filename": 100, "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(10.0)


@pytest.mark.parametrize("filename_key", ["filename", "Filename", "FileName"])
def test_filename_metadata_column_is_matched_case_insensitively(filename_key):
    # Real exports spell the filename column "filename" or "Filename"; the column is
    # matched ignoring case so a dataset using either (or "FileName") still maps its
    # samples. The sample_type_field is matched exactly, so it is unaffected.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {filename_key: "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {filename_key: "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(20.0)


def test_metadata_row_without_a_filename_column_is_dropped():
    # A metadata row that carries no filename column at all (any case) is not a
    # usable mapping and is skipped, not an error. The filename key is also found
    # when it is not the first column in the row.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {"ATTRIBUTE_Sample_Type": "ORPHAN"},  # no filename column -> dropped
            {"ATTRIBUTE_Sample_Type": "G", "filename": "A.mzXML"},  # not first key
            {"ATTRIBUTE_Sample_Type": "G", "filename": "B.mzXML"},
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]  # ORPHAN never appears
    assert result.by_id[1]["G"] == pytest.approx(20.0)  # filename found, not first


def test_filename_resolution_is_first_matching_key_in_order():
    # The filename column is matched case-insensitively. If a single row carries more
    # than one spelling ("filename" and "Filename"), the first in iteration (i.e.
    # insertion) order wins — pinned as the intentional resolution, not an accident
    # of dict ordering. A row carrying no filename-like key at all yields None.
    assert _filename({"filename": "A.mzXML", "Filename": "B.mzXML"}) == "A.mzXML"
    assert _filename({"Filename": "B.mzXML", "filename": "A.mzXML"}) == "B.mzXML"
    assert _filename({"ATTRIBUTE_Sample_Type": "G"}) is None


def test_sample_types_are_sorted():
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 1.0,
                        "B.mzXML Peak area": 1.0, "C.mzXML Peak area": 1.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "zeta"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "alpha"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "mu"},
        ],
    )
    assert AbundanceProcessor().process(inp).sample_types == ["alpha", "mu", "zeta"]


def test_feature_ids_sorted_numerically_and_blank_ids_dropped():
    # Ids sort as numbers (not lexically), and a blank/missing id row is dropped.
    inp = AbundanceInput(
        feature_table=[
            {"row ID": 10, "A.mzXML Peak area": 1.0},
            {"row ID": 2, "A.mzXML Peak area": 1.0},
            {"row ID": None, "A.mzXML Peak area": 1.0},  # dropped
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    ids = [r["Feature ID"] for r in AbundanceProcessor().process(inp).abundances]
    assert ids == [2, 10]


def test_mixed_id_types_do_not_raise():
    # A generic caller may supply mixed numeric/text feature ids (a genuine text id
    # like "alpha" from a JSON/DB source alongside integer row IDs). Sorting the mixed
    # set must not raise, and numbers sort before text — the same contract the
    # annotation side pins (test_annotation.py::test_mixed_id_types_do_not_raise), since
    # both go through the shared _sort_key, so the two tables still key consistently.
    inp = AbundanceInput(
        feature_table=[
            {"row ID": 2, "A.mzXML Peak area": 10.0},
            {"row ID": "alpha", "A.mzXML Peak area": 20.0},
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    ids = [r["Feature ID"] for r in AbundanceProcessor().process(inp).abundances]
    assert set(ids) == {2, "alpha"}  # numbers sort before text
    assert ids[0] == 2


def test_feature_id_canonicalisation_matches_annotation_side():
    # The whole point of sharing _canonical_id: the same feature supplied as str,
    # int and float collapses to ONE row with an int Feature ID, so abundances key
    # identically to an annotation table and join 1:1. First row per id wins.
    inp = AbundanceInput(
        feature_table=[
            {"row ID": "1", "A.mzXML Peak area": 10.0},
            {"row ID": 1.0, "A.mzXML Peak area": 999.0},  # same feature, loses
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    rows = AbundanceProcessor().process(inp).abundances
    assert len(rows) == 1
    assert rows[0]["Feature ID"] == 1
    assert isinstance(rows[0]["Feature ID"], int)
    assert rows[0]["G"] == pytest.approx(10.0)  # first row kept


def test_non_integer_shared_id_joins_one_to_one_across_both_processors():
    # The fixtures only carry integer ids, so this is the one join scenario they
    # don't reach: a genuinely non-integer id (1.5). Run BOTH processors over the
    # same feature and assert the emitted Feature ID matches by value AND type
    # (float, not coerced to int or str), so an annotation↔abundance join needs no
    # coercion. Shared _canonical_id is what guarantees this.
    fid = 1.5
    ann = AnnotationProcessor().process(
        AnnotationInput(
            annotations=[{"id": fid, "compound_name": "half", "score": 0.5}],
            feature_table=[
                {"row ID": fid, "row m/z": 100.0, "row retention time": 2.0}
            ],
            library=[],
        )
    ).annotations
    abund = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=[{"row ID": fid, "A.mzXML Peak area": 10.0}],
            metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        )
    ).abundances
    assert len(ann) == 1
    assert len(abund) == 1
    ann_id = ann[0]["Feature ID"]
    abund_id = abund[0]["Feature ID"]
    assert ann_id == abund_id == pytest.approx(1.5)
    assert isinstance(ann_id, float)
    assert isinstance(abund_id, float)
    # A dict keyed by the annotation id finds the abundance row with no coercion.
    assert {ann_id: ann[0]}[abund_id] is ann[0]


def test_large_integer_feature_id_keeps_full_precision():
    big = 9007199254740993  # 2**53 + 1
    inp = AbundanceInput(
        feature_table=[{"row ID": big, "A.mzXML Peak area": 5.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).abundances[0]["Feature ID"] == big


def test_feature_id_candidates_match_the_annotation_feature_table():
    # The headline cross-processor contract (abundance and annotation results join
    # one-to-one on Feature ID) requires both to recognise the SAME id columns. Both
    # processors import the list from the neutral _ids.py rather than keeping their
    # own copy (and neither depends on the other), so they can't drift; pin that all
    # three references are literally the same list object. If this ever fails, the
    # two processors could key features differently and the join breaks.
    annotation_feat_ids = _annotation_module._FEATURE_TABLE_ID_CANDIDATES
    assert _FEATURE_ID_CANDIDATES is _FEATURE_TABLE_ID_CANDIDATES
    assert annotation_feat_ids is _FEATURE_TABLE_ID_CANDIDATES


def test_each_feature_id_candidate_column_is_recognised():
    # row ID / id / featureID are all accepted, matching the annotation feature
    # table. Iterate the actual constant (not a hand-copied tuple) so this tracks
    # the candidate list if it ever changes.
    for col in _FEATURE_ID_CANDIDATES:
        inp = AbundanceInput(
            feature_table=[{col: 5, "A.mzXML Peak area": 10.0}],
            metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        )
        rows = AbundanceProcessor().process(inp).abundances
        assert [r["Feature ID"] for r in rows] == [5], col


def test_duplicate_feature_id_keeps_first_row():
    inp = AbundanceInput(
        feature_table=[
            {"row ID": 1, "A.mzXML Peak area": 100.0},
            {"row ID": 1, "A.mzXML Peak area": 999.0},  # loses
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert len(result.abundances) == 1
    assert result.by_id[1]["G"] == pytest.approx(100.0)


def test_numeric_string_intensities_coerce():
    # A plain csv.DictReader yields every cell as a string; intensities must still
    # aggregate as numbers.
    inp = AbundanceInput(
        feature_table=[{"row ID": "1", "A.mzXML Peak area": "100.0",
                        "B.mzXML Peak area": "300.0"}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(200.0)


def test_non_finite_intensity_becomes_none_not_inf():
    # An inf intensity is not a usable value: the group reduces to None, never inf.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": float("inf")}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] is None


def test_negative_intensities_are_ordinary_finite_measurements():
    # Peak areas are non-negative in real exports, but a negative cell (e.g. a
    # baseline-subtracted intensity from another pipeline) is still a finite number,
    # not a blank or ±inf — so it is kept and aggregated like any value, never dropped
    # or clamped. Pins that exclusion is about finiteness, not sign.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": -100.0,
                        "B.mzXML Peak area": 300.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    # mean([-100, 300]) = 100 — the negative counts, it is not excluded.
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(100.0)
    # the negative really is in the group: it is the min, and both cells are counted.
    assert AbundanceProcessor().process(
        replace(inp, statistic="min")
    ).by_id[1]["G"] == pytest.approx(-100.0)
    assert AbundanceProcessor().process(
        replace(inp, statistic="count")
    ).by_id[1]["G"] == pytest.approx(2.0)


@pytest.mark.parametrize("statistic", ["sum", "mean"])
def test_finite_inputs_overflowing_the_reduction_yield_none(statistic):
    # The inf tests above all feed inf as an *input*, which _aggregate masks before
    # the reducer runs. This is the other path: every input is finite, but the
    # reduction itself overflows float64 to +inf (sum — and mean, whose internal sum
    # overflows too). _aggregate's input mask can't catch that; only the scalar
    # np.isfinite guard in _to_float_or_none does. The cell must be None, never inf —
    # so deleting that guard fails here (coverage wouldn't flag it otherwise, since
    # it is the short-circuited half of an `and`).
    big = 1e308  # two of these sum to 2e308 > float64 max -> inf
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": big,
                        "B.mzXML Peak area": big}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        statistic=statistic,
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] is None


@pytest.mark.parametrize("statistic", ["sum", "mean"])
def test_overflowing_reduction_does_not_emit_a_runtime_warning(statistic):
    # The overflow above is expected and handled (-> None), so it must not leak
    # numpy's "overflow encountered in reduce" RuntimeWarning to a caller — _aggregate
    # silences it with np.errstate. Promote warnings to errors to pin that the normal
    # contract (a clean, warning-free call) holds even on the overflow path.
    big = 1e308
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": big,
                        "B.mzXML Peak area": big}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        statistic=statistic,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = AbundanceProcessor().process(inp)
    assert result.by_id[1]["G"] is None


def _inf_mixed_input(statistic: str, inf_value: float = float("inf")) -> AbundanceInput:
    # One garbage inf alongside two real measurements [5, 10] in one group.
    return AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": inf_value,
                        "B.mzXML Peak area": 5.0, "C.mzXML Peak area": 10.0}],
        metadata=[{"filename": f"{c}.mzXML", "ATTRIBUTE_Sample_Type": "G"}
                  for c in "ABC"],
        statistic=cast(Statistic, statistic),
    )


@pytest.mark.parametrize(
    "statistic, expected",
    [
        ("mean", 7.5),     # mean of the two real values, inf excluded
        ("sum", 15.0),
        ("max", 10.0),
        ("min", 5.0),
        ("median", 7.5),
        ("count", 2.0),    # two real values measured, the inf is not counted
    ],
)
def test_inf_mixed_with_real_values_is_excluded_like_a_blank(statistic, expected):
    # Regression for the bug where a single inf beside real measurements was handled
    # inconsistently per statistic: mean/sum/max collapsed to None (losing the real
    # values), median silently returned a wrong finite number, and count counted the
    # garbage. An inf must be excluded exactly like a blank/non-numeric cell —
    # masked before the reducer runs, not just on the final scalar — so every
    # statistic agrees and matches the documented "only a blank is 'not measured'"
    # contract. The sole-inf case (above) can't distinguish the two behaviours;
    # mixing inf with real data is what exposes it.
    by_id = AbundanceProcessor().process(_inf_mixed_input(statistic)).by_id
    assert by_id[1]["G"] == pytest.approx(expected)


@pytest.mark.parametrize("statistic", ["mean", "sum", "max", "min", "median", "count"])
def test_negative_inf_mixed_with_real_values_is_also_excluded(statistic):
    # -inf is masked the same as +inf (both are non-finite), so the result is
    # identical to the +inf case for every statistic.
    pos = AbundanceProcessor().process(_inf_mixed_input(statistic)).by_id[1]["G"]
    neg = AbundanceProcessor().process(
        _inf_mixed_input(statistic, inf_value=float("-inf"))
    ).by_id[1]["G"]
    assert pos == pytest.approx(neg)


def test_same_sample_under_both_conventions_is_counted_once():
    # A feature table out of spec carries the SAME sample under both column
    # conventions ("A Peak area" and "datafile:A:area"). The sample must feed its
    # group once, not twice — otherwise one physical sample is averaged/counted
    # double. count == 1 (one sample), not 2.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "datafile:A.mzXML:area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        statistic="count",
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(1.0)


def test_same_sample_both_conventions_first_column_in_table_order_wins():
    # When the duplicate columns disagree, the first in table order is the one kept
    # (consistent with how duplicate ids / metadata rows resolve elsewhere). Here the
    # reformatted column (10.0) precedes the full-export one (999.0), so the group is
    # just [10.0] — not [10, 999] averaged to 504.5, and not 999.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "datafile:A.mzXML:area": 999.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(10.0)


def test_same_sample_both_conventions_full_export_column_first_wins():
    # Symmetric partner of the test above: the "first column in table order wins" rule
    # is order-driven, not a bias toward either convention. Here the full-export column
    # (datafile:A:area = 999.0) PRECEDES the reformatted one ("A Peak area" = 10.0), so
    # the sample feeds its group once from 999.0 — not [10, 999] averaged to 504.5, and
    # not 10.0. Guards against the dedup silently preferring one convention regardless
    # of order.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "datafile:A.mzXML:area": 999.0,
                        "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(999.0)


def test_distinct_samples_under_different_conventions_both_contribute():
    # The dedup is per *sample*, not per convention: two different samples, one under
    # each convention, both feed the group (mean of [10, 30] = 20). Guards that the
    # dedup doesn't over-collapse distinct samples that merely use different formats.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "datafile:B.mzXML:area": 30.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(20.0)


def test_wide_feature_table_is_projected_and_values_are_correct():
    # A wide export (one id + two intensity columns + many unmapped columns) must
    # produce exactly the same result as the narrow equivalent — the processor
    # projects to the columns it reads before aggregating, so the hundreds of
    # unmapped columns neither leak into the output nor change the numbers.
    wide_row: dict[str, Any] = {
        "row ID": 1, "A.mzXML Peak area": 10.0, "B.mzXML Peak area": 30.0
    }
    for i in range(300):
        wide_row[f"unmapped_{i}"] = "junk"
    meta = [{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}]
    wide = AbundanceProcessor().process(
        AbundanceInput(feature_table=[wide_row], metadata=meta)
    )
    narrow = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                            "B.mzXML Peak area": 30.0}],
            metadata=meta,
        )
    )
    assert wide.abundances == narrow.abundances
    assert wide.by_id[1]["G"] == pytest.approx(20.0)
    # The output row carries only Feature ID + sample types — no unmapped column.
    assert list(wide.abundances[0].keys()) == ["Feature ID", "G"]


def test_large_wide_input_processes_correctly_and_promptly():
    # Size/perf smoke guard for the per-cell render loop: a tall table (many features,
    # several sample columns, mixed blank/zero/inf/string cells) must stay correct and
    # quick. The float/None contract is pinned on known rows so a future vectorisation
    # of the loop can't silently change rendering; the time bound is a coarse tripwire
    # (it trips only on a catastrophic regression, e.g. a per-feature Series.iloc), not
    # a micro-benchmark.
    n_features = 2000
    samples = {"G": ["g1", "g2", "g3"], "H": ["h1", "h2", "h3"]}
    metadata = [
        {"filename": f"{s}.mzXML", "ATTRIBUTE_Sample_Type": stype}
        for stype, names in samples.items()
        for s in names
    ]
    feature_table: list[dict[str, Any]] = []
    for i in range(n_features):
        row: dict[str, Any] = {"row ID": i}
        for names in samples.values():
            for s in names:
                row[f"{s}.mzXML Peak area"] = float(i)
        feature_table.append(row)
    # A couple of rows carry mixed cells (blank / zero / inf / numeric string) to pin
    # the render contract over the loop.
    feature_table[0].update(
        {"g1.mzXML Peak area": None, "g2.mzXML Peak area": 0.0,
         "g3.mzXML Peak area": float("inf")}
    )
    feature_table[1].update(
        {"h1.mzXML Peak area": "5", "h2.mzXML Peak area": None,
         "h3.mzXML Peak area": None}
    )

    start = time.perf_counter()
    result = AbundanceProcessor().process(
        AbundanceInput(feature_table=feature_table, metadata=metadata)
    )
    elapsed = time.perf_counter() - start

    assert len(result.abundances) == n_features
    assert result.sample_types == ["G", "H"]
    by_id = result.by_id
    assert by_id[0]["G"] == 0.0 and isinstance(by_id[0]["G"], float)  # [blank,0,inf]->0
    assert by_id[1]["H"] == pytest.approx(5.0)  # group H ["5",blank,blank] -> 5.0
    for row in result.abundances:  # every cell is float|None, never a numpy scalar/NaN
        for stype in result.sample_types:
            assert row[stype] is None or isinstance(row[stype], float)
    assert elapsed < 10.0  # coarse tripwire, not a micro-benchmark


def test_ragged_feature_table_still_finds_id_and_intensity_columns():
    # Column discovery unions keys across all records (not just the first), so a
    # table where the first row happens to omit a sample column still groups it.
    inp = AbundanceInput(
        feature_table=[
            {"row ID": 1, "A.mzXML Peak area": 10.0},
            {"row ID": 2, "A.mzXML Peak area": 20.0, "B.mzXML Peak area": 40.0},
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "H"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G", "H"]  # B discovered from the 2nd row
    assert result.by_id[1]["H"] is None        # feature 1 had no B value
    assert result.by_id[2]["H"] == pytest.approx(40.0)


@pytest.mark.parametrize(
    "bad, label",
    [
        (pd.DataFrame([{"row ID": 1}]), "a DataFrame"),
        ("not a list", "a string"),
        ([1, 2, 3], "a list of non-dicts"),
    ],
)
def test_process_rejects_non_records_feature_table(bad, label):
    # The records-in contract is guarded: passing a DataFrame (the thing records come
    # from) or any non-list-of-dicts raises a clear TypeError at the boundary, not an
    # opaque failure deep inside pandas.
    with pytest.raises(TypeError):
        AbundanceProcessor().process(AbundanceInput(feature_table=bad, metadata=[]))


def test_process_rejects_non_records_metadata():
    with pytest.raises(TypeError, match="metadata must be a list"):
        AbundanceProcessor().process(
            AbundanceInput(
                feature_table=[{"row ID": 1, "A.mzXML Peak area": 1.0}],
                metadata="nope",  # type: ignore[arg-type]
            )
        )


def test_empty_feature_table_yields_no_abundances():
    result = AbundanceProcessor().process(
        AbundanceInput(metadata=[{"filename": "A.mzXML",
                                  "ATTRIBUTE_Sample_Type": "G"}])
    )
    assert result.abundances == []
    assert result.sample_types == []


def test_empty_metadata_yields_no_abundances():
    # No metadata -> no sample-type mapping -> no groups -> empty (not a crash).
    result = AbundanceProcessor().process(
        AbundanceInput(feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}])
    )
    assert result.abundances == []
    assert result.sample_types == []


def test_feature_table_without_id_column_yields_no_abundances():
    # No recognisable feature-id column -> nothing to key on -> empty (not a crash).
    inp = AbundanceInput(
        feature_table=[{"A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).abundances == []


def test_feature_table_without_any_intensity_columns_yields_no_abundances():
    # A feature table with an id but no recognised intensity columns has no groups.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "row m/z": 300.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).abundances == []


def test_process_is_idempotent_and_does_not_mutate_input():
    original = {"row ID": 1, "A.mzXML Peak area": 10.0}
    meta = [{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}]
    inp = AbundanceInput(feature_table=[dict(original)], metadata=meta)
    proc = AbundanceProcessor()
    first = proc.process(inp).abundances
    second = proc.process(inp).abundances
    assert first == second
    assert inp.feature_table == [original]  # input untouched


def test_io_container_defaults_are_empty_and_independent():
    a, b = AbundanceInput(), AbundanceInput()
    assert a.feature_table == a.metadata == []
    assert a.feature_table is not b.feature_table
    assert a.sample_type_field == "ATTRIBUTE_Sample_Type"
    assert a.statistic == "mean"
    assert a.measure == "area"
    assert a.strict is False
    assert AbundanceResult().abundances == []
    assert AbundanceResult().sample_types == []


def test_by_id_keys_records_by_feature_id():
    result = AbundanceProcessor().process(_simple_input())
    by_id = result.by_id
    assert set(by_id) == {1, 2}
    assert by_id[1] is result.abundances[0]  # same objects, not copies


def test_by_id_is_empty_for_empty_result():
    assert AbundanceResult().by_id == {}


def test_by_id_raises_on_record_missing_feature_id():
    # by_id keys on record["Feature ID"]; a record lacking it raises KeyError.
    result = AbundanceResult(abundances=[{"G": 1.0}], sample_types=["G"])
    with pytest.raises(KeyError):
        _ = result.by_id


def test_by_id_collapses_duplicate_feature_ids_keeping_last():
    # A caller can edit the list to repeat an id; by_id keeps the last for it
    # (plain dict-comprehension behaviour), one entry per distinct id.
    result = AbundanceResult(
        abundances=[
            {"Feature ID": 1, "G": 1.0},
            {"Feature ID": 1, "G": 2.0},
        ],
        sample_types=["G"],
    )
    assert set(result.by_id) == {1}
    assert result.by_id[1]["G"] == pytest.approx(2.0)


def test_abundance_result_equality_is_by_fields():
    # Dataclass value-equality over both fields.
    a = AbundanceResult(abundances=[{"Feature ID": 1, "G": 1.0}], sample_types=["G"])
    b = AbundanceResult(abundances=[{"Feature ID": 1, "G": 1.0}], sample_types=["G"])
    assert a == b
    assert a != AbundanceResult(
        abundances=[{"Feature ID": 2, "G": 1.0}], sample_types=["G"]
    )


def test_numpy_scalar_intensities_aggregate():
    # pandas hands back numpy scalars; they must aggregate to plain Python floats.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": np.float64(100.0),
                        "B.mzXML Peak area": np.int64(300)}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    value = AbundanceProcessor().process(inp).by_id[1]["G"]
    assert value == pytest.approx(200.0)
    assert isinstance(value, float)


# ---------------------------------------------------------------------------
# candidate_fields — the metadata columns worth offering as a grouping field
# ---------------------------------------------------------------------------


def test_candidate_fields_excludes_filename_case_insensitively():
    # Both "filename" and "Filename" identify the sample; neither is a group.
    assert candidate_fields([{"Filename": "A.mzXML", "ATTRIBUTE_Specie": "x"}]) == [
        "ATTRIBUTE_Specie"
    ]
    assert candidate_fields([{"filename": "A.mzXML", "ATTRIBUTE_Genus": "y"}]) == [
        "ATTRIBUTE_Genus"
    ]


def test_candidate_fields_excludes_unnamed_and_all_blank_columns():
    # An unnamed column ("") names no attribute; an all-blank column (every value
    # missing or whitespace) would map nothing. Both are dropped; a column with even
    # one non-blank value is kept.
    meta = [
        {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G", "": "x", "Empty": "  "},
        {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "", "": "y", "Empty": "  "},
    ]
    assert candidate_fields(meta) == ["ATTRIBUTE_Sample_Type"]


def test_candidate_fields_keeps_column_with_any_nonblank_value():
    meta = [
        {"filename": "A.mzXML", "ATTRIBUTE_Batch": ""},
        {"filename": "B.mzXML", "ATTRIBUTE_Batch": "2"},  # one non-blank -> kept
    ]
    assert candidate_fields(meta) == ["ATTRIBUTE_Batch"]


def test_candidate_fields_preserves_header_order():
    meta = [
        {"filename": "A", "ATTRIBUTE_Z": "1", "ATTRIBUTE_A": "2",
         "mzmine_sample_type": "s"}
    ]
    assert candidate_fields(meta) == [
        "ATTRIBUTE_Z", "ATTRIBUTE_A", "mzmine_sample_type"
    ]


def test_candidate_fields_tolerates_ragged_rows_and_empty_metadata():
    # No columns at all -> empty list (the legitimate empty-input case). A column some
    # rows omit is still a candidate when any row carries a value for it.
    assert candidate_fields([]) == []
    meta = [{"filename": "A", "ATTRIBUTE_Organ": "Leaf"}, {"filename": "B"}]
    assert candidate_fields(meta) == ["ATTRIBUTE_Organ"]


def test_candidate_fields_tolerates_non_str_header():
    # Defensive: a non-str key names no attribute and is skipped, not crashed on. The
    # cast feeds a deliberately off-type record (int key) past the str-keyed signature,
    # mirroring test_annotation.py's cast("dict[str, Any]", ...) for bad inputs.
    meta = [cast("dict[str, Any]", {0: "x", "filename": "A", "ATTRIBUTE_X": "y"})]
    assert candidate_fields(meta) == ["ATTRIBUTE_X"]


# ---------------------------------------------------------------------------
# process_fields — group by several fields, always returning {field: result}
# ---------------------------------------------------------------------------


def _multi_field_input() -> AbundanceInput:
    # One feature; three samples under two overlapping groupings — by Organ
    # (Leaf/Stem/Blank) and by Genus (G/Blank). "Blank" is a group under BOTH, to
    # exercise that the per-field dict never collides on a shared label.
    return AbundanceInput(
        feature_table=[
            {"row ID": 1, "A.mzXML Peak area": 100.0, "B.mzXML Peak area": 300.0,
             "C.mzXML Peak area": 50.0},
        ],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Organ": "Leaf", "ATTRIBUTE_Genus": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Organ": "Stem", "ATTRIBUTE_Genus": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Organ": "Blank",
             "ATTRIBUTE_Genus": "Blank"},
        ],
    )


def test_process_fields_returns_dict_keyed_by_field():
    result = AbundanceProcessor().process_fields(
        _multi_field_input(), ["ATTRIBUTE_Organ", "ATTRIBUTE_Genus"]
    )
    assert set(result) == {"ATTRIBUTE_Organ", "ATTRIBUTE_Genus"}
    assert all(isinstance(r, AbundanceResult) for r in result.values())
    # Keyed by field, so the shared label "Blank" lives independently under each.
    assert "Blank" in result["ATTRIBUTE_Organ"].sample_types
    assert "Blank" in result["ATTRIBUTE_Genus"].sample_types


def test_process_fields_single_field_is_still_a_dict():
    result = AbundanceProcessor().process_fields(
        _multi_field_input(), ["ATTRIBUTE_Organ"]
    )
    assert set(result) == {"ATTRIBUTE_Organ"}
    assert isinstance(result["ATTRIBUTE_Organ"], AbundanceResult)


def test_process_fields_matches_process_per_field():
    # Each per-field result is exactly what process() returns for that field.
    data = _multi_field_input()
    proc = AbundanceProcessor()
    grouped = proc.process_fields(data, ["ATTRIBUTE_Organ", "ATTRIBUTE_Genus"])
    for sample_field in ("ATTRIBUTE_Organ", "ATTRIBUTE_Genus"):
        assert grouped[sample_field] == proc.process(
            replace(data, sample_type_field=sample_field)
        )


def test_process_fields_carries_statistic_through_to_every_field():
    # process_fields must thread the input's `statistic` through to each field (via the
    # shared _Resolved), not silently reset to the "mean" default. Every other
    # process_fields test uses the default, so pin a non-default: group by both fields
    # with statistic="count" and check each per-field result both equals the
    # single-field process() for that field and matches the recomputed counts.
    data = replace(_multi_field_input(), statistic="count")
    proc = AbundanceProcessor()
    grouped = proc.process_fields(data, ["ATTRIBUTE_Organ", "ATTRIBUTE_Genus"])
    for field_name in ("ATTRIBUTE_Organ", "ATTRIBUTE_Genus"):
        assert grouped[field_name] == proc.process(
            replace(data, sample_type_field=field_name)
        )
    # count is "samples measured", not a mean. Organ: Leaf=[A], Stem=[B], Blank=[C].
    organ = grouped["ATTRIBUTE_Organ"].by_id[1]
    assert organ["Leaf"] == pytest.approx(1.0)
    assert organ["Stem"] == pytest.approx(1.0)
    assert organ["Blank"] == pytest.approx(1.0)
    # Genus: G=[A, B] -> 2, Blank=[C] -> 1.
    genus = grouped["ATTRIBUTE_Genus"].by_id[1]
    assert genus["G"] == pytest.approx(2.0)
    assert genus["Blank"] == pytest.approx(1.0)


def test_process_fields_carries_measure_through_to_every_field():
    # Mirror of the statistic test for `measure`: a non-default measure ("height",
    # which lives only in the full MZmine export) must reach every field. If measure
    # were reset to the "area" default, these datafile:<s>:height columns would match
    # nothing and the result would be empty — so a non-empty group proves it threads.
    data = AbundanceInput(
        feature_table=[{"id": 1, "datafile:A.mzXML:height": 10.0,
                        "datafile:B.mzXML:height": 30.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Organ": "Leaf",
                   "ATTRIBUTE_Genus": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Organ": "Stem",
                   "ATTRIBUTE_Genus": "G"}],
        measure="height",
    )
    grouped = AbundanceProcessor().process_fields(data, ["ATTRIBUTE_Genus"])
    assert grouped["ATTRIBUTE_Genus"].by_id[1]["G"] == pytest.approx(20.0)


def test_process_fields_threads_detection_rate_measure():
    # measure="detection_rate" threads through process_fields to every field, like any
    # other measure (process threads it via _Resolved). The "height" threading test and
    # the single-field detection_rate test don't cover this combination together.
    data = AbundanceInput(
        feature_table=[{"id": 1,
                        "datafile:A.mzXML:feature_state": "DETECTED",
                        "datafile:B.mzXML:feature_state": "UNKNOWN",
                        "datafile:C.mzXML:feature_state": "DETECTED"}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Organ": "Leaf", "ATTRIBUTE_Genus": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Organ": "Stem", "ATTRIBUTE_Genus": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Organ": "Leaf", "ATTRIBUTE_Genus": "G"},
        ],
        measure="detection_rate",
    )
    grouped = AbundanceProcessor().process_fields(
        data, ["ATTRIBUTE_Organ", "ATTRIBUTE_Genus"]
    )
    organ = grouped["ATTRIBUTE_Organ"].by_id[1]
    assert organ["Leaf"] == pytest.approx(1.0)  # A, C both DETECTED
    assert organ["Stem"] == pytest.approx(0.0)  # B UNKNOWN
    genus = grouped["ATTRIBUTE_Genus"].by_id[1]
    assert genus["G"] == pytest.approx(2 / 3)   # 2 DETECTED of 3


def test_process_fields_empty_selection_raises():
    with pytest.raises(ValueError, match="at least one field"):
        AbundanceProcessor().process_fields(_multi_field_input(), [])


def test_process_fields_unknown_field_raises_listing_columns():
    with pytest.raises(ValueError, match="sample_type_field 'ATTRIBUTE_Nope'"):
        AbundanceProcessor().process_fields(_multi_field_input(), ["ATTRIBUTE_Nope"])


def test_process_fields_validates_records_once_at_the_boundary():
    # I1/I2: process_fields resolves the shared, field-independent work — record-shape
    # validation and the feature-table column scan — a single time up front (via
    # _resolve), not once per field. A DataFrame where records are expected therefore
    # raises the same clear TypeError as process(), even on the fields=None default
    # path, which previously inspected the metadata (via candidate_fields) before any
    # validation and could return {} without ever flagging a bad feature_table.
    with pytest.raises(TypeError, match="feature_table must be a list"):
        AbundanceProcessor().process_fields(
            AbundanceInput(
                feature_table=cast("Any", pd.DataFrame([{"row ID": 1}])), metadata=[]
            )
        )
    with pytest.raises(TypeError, match="metadata must be a list"):
        AbundanceProcessor().process_fields(
            AbundanceInput(
                feature_table=[{"row ID": 1, "A.mzXML Peak area": 1.0}],
                metadata=cast("Any", "nope"),
            )
        )


def test_process_fields_deduplicates_preserving_order():
    result = AbundanceProcessor().process_fields(
        _multi_field_input(), ["ATTRIBUTE_Genus", "ATTRIBUTE_Organ", "ATTRIBUTE_Genus"]
    )
    assert list(result) == ["ATTRIBUTE_Genus", "ATTRIBUTE_Organ"]


def test_process_fields_default_uses_sample_type_when_present():
    # None -> just ATTRIBUTE_Sample_Type when the metadata carries it, even though
    # other attribute columns are present.
    data = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G",
                   "ATTRIBUTE_Organ": "Leaf"}],
    )
    assert set(AbundanceProcessor().process_fields(data)) == {"ATTRIBUTE_Sample_Type"}


def test_process_fields_default_falls_back_to_all_candidates():
    # None, no ATTRIBUTE_Sample_Type -> every candidate column (batch_0's situation).
    result = AbundanceProcessor().process_fields(_multi_field_input())
    assert set(result) == {"ATTRIBUTE_Organ", "ATTRIBUTE_Genus"}


def test_process_fields_default_falls_back_when_sample_type_is_all_blank():
    # The default (fields=None) uses ATTRIBUTE_Sample_Type alone only when it is a real
    # candidate. Present but entirely blank, candidate_fields drops it, so the default
    # must fall back to the other candidates — not key on an all-blank column that would
    # group nothing. (The present-and-non-blank and fully-absent cases are the two tests
    # above; this pins the present-but-blank middle case.)
    data = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "",
             "ATTRIBUTE_Organ": "Leaf"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "   ",
             "ATTRIBUTE_Organ": "Stem"},
        ],
    )
    assert "ATTRIBUTE_Sample_Type" not in candidate_fields(data.metadata)  # all-blank
    grouped = AbundanceProcessor().process_fields(data)
    assert set(grouped) == {"ATTRIBUTE_Organ"}  # fell back, not the blank column
    assert grouped["ATTRIBUTE_Organ"].sample_types == ["Leaf", "Stem"]


def test_process_fields_default_empty_metadata_is_empty_dict():
    # None + nothing usable -> {} (the empty-input outcome, not an error).
    assert AbundanceProcessor().process_fields(AbundanceInput()) == {}


def test_process_fields_field_present_but_mapping_nothing_is_empty_not_error():
    # A field can be a valid candidate (present + non-blank, so it passes validation)
    # yet produce no groups because its samples never match an intensity column. In
    # process_fields that must come back as {field: <empty result>} — mirroring the
    # single-field empty-but-not-error case (test_sample_type_field_present_but_
    # matching_nothing_is_not_an_error) — not raise.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        # ORPHAN.mzXML matches no intensity column -> no group forms.
        metadata=[{"filename": "ORPHAN.mzXML", "ATTRIBUTE_X": "g"}],
    )
    result = AbundanceProcessor().process_fields(inp, ["ATTRIBUTE_X"])
    assert set(result) == {"ATTRIBUTE_X"}
    assert result["ATTRIBUTE_X"].abundances == []
    assert result["ATTRIBUTE_X"].sample_types == []


def test_process_fields_strict_raises_when_a_field_maps_nothing():
    # strict threads through process_fields (via the shared _Resolved) into each
    # field's _result_for_field, exactly as in process(). Every other strict test
    # drives process() directly, so this is the one that pins strict raising inside a
    # multi-field run: a present, valid field whose samples line up with no intensity
    # column raises the same ValueError. (The non-strict counterpart — an empty result
    # per field, not a raise — is the test just above.)
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        # ORPHAN.mzXML matches no intensity column, so 'area' lines up with nothing.
        metadata=[{"filename": "ORPHAN.mzXML", "ATTRIBUTE_X": "g"}],
        strict=True,
    )
    with pytest.raises(ValueError, match="none lined up"):
        AbundanceProcessor().process_fields(inp, ["ATTRIBUTE_X"])
    # Without strict, the same field comes back as an empty result rather than raising.
    nonstrict = AbundanceProcessor().process_fields(
        replace(inp, strict=False), ["ATTRIBUTE_X"]
    )
    assert nonstrict["ATTRIBUTE_X"].abundances == []


def test_process_fields_ignores_data_sample_type_field():
    # data.sample_type_field configures process(), not process_fields(): the grouping
    # columns come solely from `fields`, so a bogus sample_type_field is irrelevant.
    data = replace(_multi_field_input(), sample_type_field="DOES_NOT_EXIST")
    result = AbundanceProcessor().process_fields(data, ["ATTRIBUTE_Organ"])
    assert set(result) == {"ATTRIBUTE_Organ"}


def test_process_fields_does_not_mutate_input():
    data = _multi_field_input()
    AbundanceProcessor().process_fields(data, ["ATTRIBUTE_Organ"])
    assert data.sample_type_field == "ATTRIBUTE_Sample_Type"  # field passed through
    assert data.metadata[0]["ATTRIBUTE_Organ"] == "Leaf"
