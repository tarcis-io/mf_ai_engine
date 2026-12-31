"""Tests for AnnotationProcessor — the records-in / records-out annotation builder."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from mf_ai_engine import Processor
from mf_ai_engine.processors._records import _to_text
from mf_ai_engine.processors.annotation import (
    _ANNOTATION_FIELDS,
    _ANNOTATION_ID_CANDIDATES,
    _ANNOTATION_INPUT_COLUMNS,
    _FEATURE_TABLE_FIELDS,
    _FEATURE_TABLE_ID_CANDIDATES,
    _FEATURE_TABLE_INPUT_COLUMNS,
    _LIBRARY_FIELDS,
    _LIBRARY_ID_CANDIDATES,
    _LIBRARY_INPUT_COLUMNS,
    _NUMERIC_COLUMNS,
    ANNOTATION_COLUMNS,
    AnnotationInput,
    AnnotationProcessor,
    AnnotationResult,
    _records_to_frame,
)


def _sample_input() -> AnnotationInput:
    return AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "Skimmianine", "adduct": "[M+H]+",
             "score": 0.95, "precursor_mz": 300.0865, "mol_formula": "C14H13NO4",
             "smiles": "COc1ccc2ccnc(OC)c2c1OC", "inchi": "InChI=1S/C14H13NO4",
             "inchi_key": "SFABWPFELYNUDO-UHFFFAOYSA-N",
             "rt": 5.4, "cas": "123-45-6", "method": "spectral_library_annotation",
             "usi": "mzspec:LIB:1", "query_spectrum_usi": "mzspec:RUN:1",
             "entry_id": "CCMSLIB00009999"},
            {"id": 2, "compound_name": "Glucose", "adduct": "[M+H]+",
             "score": 0.80, "mol_formula": "C6H12O6"},  # no precursor/smiles/etc.
        ],
        feature_table=[
            {"row ID": 1, "row m/z": 300.0870, "row retention time": 5.5,
             "neutral M mass": 299.0797, "best ion": "[M+H]+",
             "mz": 300.09, "area": 1000.0,
             "molecular_networking:net_cluster_size": 5,
             "preferred_annotation:compound_name": "Skimmianine",
             "preferred_annotation:score": 0.97,
             "lipid_annotations:lipid_annotations": "LPC 18:3"},
            # feature 2: no neutral mass / best ion columns
            {"row ID": 2, "row m/z": 180.0634, "row retention time": 1.2},
        ],
        library=[
            {"#Scan#": 1, "Compound_Name": "Skimmianine", "MQScore": 0.90,
             "Precursor_MZ": 300.0870, "ExactMass": 299.0797,
             "Adduct": "[M+H]+", "molecular_formula": "C14H13NO4",
             "Smiles": "COc1ccc2ccnc(OC)c2c1OC",
             "INCHI": "InChI=1S/C14H13NO4/gnps",
             "InChIKey": "SFABWPFELYNUDO-UHFFFAOYSA-N",
             "LibraryName": "GNPS-LIBRARY.mgf", "SpectrumID": "CCMSLIB00000001",
             "IonMode": "Positive", "LibraryQualityString": "Gold",
             "MZErrorPPM": 2.5, "SharedPeaks": 12,
             "MassDiff": 0.0012, "NumberHits": 3, "Library_Class": 1,
             "Compound_Source": "Crude", "InChIKey-Planar": "SFABWPFELYNUDO",
             "Organism": "MSNLIB-POSITIVE",
             "npclassifier_pathway": "Alkaloids",
             "npclassifier_superclass": "Pseudoalkaloids",
             "npclassifier_class": "Furoquinoline alkaloids",
             "superclass": "Organoheterocyclic compounds",
             "class": "Quinolines", "subclass": "Furoquinolines"},
        ],
    )


def test_annotation_processor_is_a_processor():
    assert issubclass(AnnotationProcessor, Processor)


def test_annotation_processor_inherits_name_from_base():
    # AnnotationProcessor defines no __init__, so it inherits the base Processor's
    # optional name (defaulting to the class name). Lock that public behavior in
    # so a future refactor that adds __init__ can't silently drop it.
    assert AnnotationProcessor().name == "AnnotationProcessor"
    assert AnnotationProcessor(name="merge-step").name == "merge-step"


def test_numeric_columns_are_a_subset_of_the_schema():
    # Guards the single-source-of-truth invariant: every column flagged numeric
    # must be a real output column, so a rename in one place can't silently leave
    # _NUMERIC_COLUMNS pointing at a column that no longer exists.
    assert _NUMERIC_COLUMNS <= set(ANNOTATION_COLUMNS)


def test_numeric_columns_are_derived_from_field_tags_covering_whole_schema():
    # _NUMERIC_COLUMNS is DERIVED from the specs' _NUM/_TXT tags, not a hand-maintained
    # parallel set, so it can't silently drift from the field maps. Recompute it from
    # the specs and assert equality; and assert the specs tag every schema column
    # exactly once (Feature ID aside), so no mapped field can exist without declaring
    # how it renders — the gap the old parallel set left open (add a numeric field,
    # forget the set, and it would have emitted as text with nothing to catch it).
    from mf_ai_engine.processors.annotation import (
        _ANNOTATION_SPEC,
        _FEATURE_TABLE_SPEC,
        _LIBRARY_SPEC,
        _NUM,
    )

    specs = (_FEATURE_TABLE_SPEC, _ANNOTATION_SPEC, _LIBRARY_SPEC)
    recomputed = {
        out for spec in specs for out, (_src, kind) in spec.items() if kind == _NUM
    }
    assert set(_NUMERIC_COLUMNS) == recomputed
    tagged = [out for spec in specs for out in spec]
    assert len(tagged) == len(set(tagged))  # no output column tagged in two specs
    assert set(tagged) == set(ANNOTATION_COLUMNS) - {"Feature ID"}  # every one tagged


def test_every_column_renders_per_its_numeric_or_text_tag():
    # End-to-end render lock over the whole schema: feed a numeric value into every
    # mapped source column across all three tables and assert each OUTPUT column's type
    # matches its tag — numeric -> float, text -> str. Confirms all ~135 columns are
    # emitted and rendered via the derived _NUMERIC_COLUMNS, none crashing or coming
    # back a numpy scalar. (The fixture suites pin these types on real data too.)
    ann = {"id": 1, **{src: 1 for src in _ANNOTATION_FIELDS.values()}}
    feat = {"row ID": 1, **{src: 1 for src in _FEATURE_TABLE_FIELDS.values()}}
    lib = {"#Scan#": 1, **{src: 1 for src in _LIBRARY_FIELDS.values()}}
    row = AnnotationProcessor().process(
        AnnotationInput(annotations=[ann], feature_table=[feat], library=[lib])
    ).annotations[0]
    for col in ANNOTATION_COLUMNS:
        if col == "Feature ID":
            continue
        if col in _NUMERIC_COLUMNS:
            assert isinstance(row[col], float), f"{col} should render numeric (float)"
        else:
            assert isinstance(row[col], str), f"{col} should render text (str)"


def test_numeric_and_text_columns_render_per_cell_over_mixed_rows():
    # Backstop for the per-cell render loop (_column_values): pin the float/None/str
    # contract across MANY rows with mixed cells in one column, so a future
    # vectorisation of that loop can't silently change rendering. Numeric column
    # ("RT (MZmine)" <- "rt"): zero kept as 0.0, inf -> None, numeric string -> float,
    # absent -> None. Text column ("Compound MZmine" <- "compound_name"): int -> "7"
    # (no ".0"), blank -> "", text verbatim.
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "Caffeine", "score": 0.5, "rt": 0.0},
            {"id": 2, "compound_name": 7, "score": 0.5, "rt": float("inf")},
            {"id": 3, "compound_name": "", "score": 0.5, "rt": "4.5"},
            {"id": 4, "compound_name": "x", "score": 0.5},  # "rt" absent on this row
        ],
        feature_table=[],
        library=[],
    )
    by_id = {r["Feature ID"]: r for r in AnnotationProcessor().process(inp).annotations}
    # numeric column: float | None, zero kept, inf/absent -> None, string coerced
    assert by_id[1]["RT (MZmine)"] == 0.0
    assert isinstance(by_id[1]["RT (MZmine)"], float)
    assert by_id[2]["RT (MZmine)"] is None                # inf -> None
    assert by_id[3]["RT (MZmine)"] == pytest.approx(4.5)  # "4.5" -> float
    assert by_id[4]["RT (MZmine)"] is None                # absent -> None
    # text column: str, int rendered without ".0", blank -> ""
    assert by_id[1]["Compound MZmine"] == "Caffeine"
    assert by_id[2]["Compound MZmine"] == "7"
    assert by_id[3]["Compound MZmine"] == ""
    assert by_id[4]["Compound MZmine"] == "x"


def test_schema_has_no_duplicate_columns():
    # The schema is assembled by splatting three field maps into one list; a field
    # map edit that accidentally reused an output name would duplicate a key and
    # make one column silently overwrite another. Guard the names stay unique.
    assert len(ANNOTATION_COLUMNS) == len(set(ANNOTATION_COLUMNS))


def test_schema_column_order_is_exact():
    # Pin the full output schema AND its order. The row-key tests only check rows
    # match ANNOTATION_COLUMNS, so they'd follow a reorder silently; this asserts
    # the intended order (feature-intrinsic fields, then parallel MZmine / GNPS
    # blocks) explicitly.
    assert list(ANNOTATION_COLUMNS) == [
        "Feature ID",
        "m/z",
        "RT (min)",
        "Neutral Mass",
        "Best Ion",
        "Ion Mobility",
        "Ion Mobility Unit",
        "CCS",
        "Intensity Measure",
        "Auto MS2 Verify",
        "Feature m/z",
        "Feature RT (min)",
        "Feature Area",
        "Feature Height",
        "Intensity Range Min",
        "Intensity Range Max",
        "m/z Range Min",
        "m/z Range Max",
        "RT Range Min",
        "RT Range Max",
        "Area RSD",
        "Height RSD",
        "Correlation Group ID",
        "Annotation Network Number",
        "Partners",
        "Identified By N",
        "Charge",
        "MS2 Scans",
        "Alignment Rate",
        "Aligned Features N",
        "Extra Aligned Features",
        "Alignment m/z Diff",
        "Alignment m/z Diff (ppm)",
        "Alignment RT Error",
        "Alignment Ion Mobility Error",
        "Alignment Weighted Distance",
        "Feature Group",
        "Molecular Network Cluster",
        "Molecular Network Community",
        "Molecular Network Cluster Size",
        "Molecular Network Community Size",
        "Molecular Network Edges",
        "Ion Identity",
        "Ion Identity Neutral Mass",
        "Ion Identity IIN ID",
        "Ion Identity List Size",
        "Ion Identity Partner Rows",
        "Ion Identity Consensus Formulas",
        "Ion Identity Simple Formulas",
        "MZmine Match Score",
        "Spectral Match Name",
        "Spectral Match Compound",
        "Spectral Match Formula",
        "Spectral Match Adduct",
        "Spectral Match SMILES",
        "Spectral Match Isomeric SMILES",
        "Spectral Match InChI",
        "Spectral Match CAS",
        "Spectral Match Entry",
        "Spectral Match Database",
        "Spectral Match Precursor m/z",
        "Spectral Match Neutral Mass",
        "Spectral Match m/z Diff",
        "Spectral Match m/z Diff (ppm)",
        "Spectral Match RT Error",
        "Spectral Match Matching Signals",
        "Spectral Match Explained Intensity",
        "Preferred Annotation",
        "Preferred Database",
        "Preferred Compound",
        "Preferred Formula",
        "Preferred Adduct",
        "Preferred SMILES",
        "Preferred Isomeric SMILES",
        "Preferred InChI",
        "Preferred CAS",
        "Preferred Score",
        "Preferred Precursor m/z",
        "Preferred Neutral Mass",
        "Preferred m/z Diff",
        "Preferred m/z Diff (ppm)",
        "Preferred RT Error",
        "Preferred Matching Signals",
        "Preferred Explained Intensity",
        "Preferred Annotation Method",
        "Lipid Name",
        "Lipid Quality Score",
        "Lipid Formula",
        "Lipid Adduct",
        "Lipid m/z Diff (ppm)",
        "Lipid Explained Intensity",
        "Score MZmine",
        "Precursor m/z (MZmine)",
        "RT (MZmine)",
        "Ion Mobility (MZmine)",
        "CCS (MZmine)",
        "Compound MZmine",
        "IUPAC Name MZmine",
        "Adduct MZmine",
        "Formula MZmine",
        "SMILES MZmine",
        "Isomeric SMILES MZmine",
        "InChI MZmine",
        "InChIKey MZmine",
        "CAS (MZmine)",
        "Library Entry (MZmine)",
        "Internal ID (MZmine)",
        "Method (MZmine)",
        "USI (MZmine)",
        "Query USI (MZmine)",
        "Score GNPS",
        "Number of Hits (GNPS)",
        "Precursor m/z (GNPS)",
        "Exact Mass (GNPS)",
        "Query m/z (GNPS)",
        "Library m/z (GNPS)",
        "Charge (GNPS)",
        "Query Charge (GNPS)",
        "RT Query (GNPS)",
        "TIC Query (GNPS)",
        "Compound GNPS",
        "Adduct GNPS",
        "Formula GNPS",
        "SMILES GNPS",
        "InChI GNPS",
        "InChI Aux (GNPS)",
        "InChIKey GNPS",
        "InChIKey Planar (GNPS)",
        "CAS (GNPS)",
        "PubMed ID (GNPS)",
        "Library Name (GNPS)",
        "Library Entry (GNPS)",
        "Library Scan (GNPS)",
        "Library USI (GNPS)",
        "Ion Mode (GNPS)",
        "Library Quality (GNPS)",
        "Library Class (GNPS)",
        "MZ Error ppm (GNPS)",
        "Mass Error Da (GNPS)",
        "Shared Peaks (GNPS)",
        "Compound Source (GNPS)",
        "Organism (GNPS)",
        "Ion Source (GNPS)",
        "Instrument (GNPS)",
        "PI (GNPS)",
        "Data Collector (GNPS)",
        "Spectrum File (GNPS)",
        "File Scan Unique ID (GNPS)",
        "Update Workflow Name (GNPS)",
        "Tags (GNPS)",
        "NPClassifier Pathway",
        "NPClassifier Superclass",
        "NPClassifier Class",
        "Superclass (GNPS)",
        "Class (GNPS)",
        "Subclass (GNPS)",
    ]


def test_schema_is_derived_from_the_field_maps_in_order():
    # Pin the *construction rule* (the thing that could silently break), not just a
    # literal snapshot: the schema is "Feature ID" followed by the three field maps,
    # spliced in order. test_schema_column_order_is_exact keeps the full literal as
    # belt-and-suspenders; this guards that the derivation itself stays intact, so a
    # field added to a map flows into ANNOTATION_COLUMNS without also editing a hand-
    # written list.
    # A tuple (not a list), so the public schema can't be mutated in place.
    assert ANNOTATION_COLUMNS == (
        "Feature ID",
        *_FEATURE_TABLE_FIELDS,
        *_ANNOTATION_FIELDS,
        *_LIBRARY_FIELDS,
    )


def test_input_column_lists_are_derived_from_ids_and_field_maps():
    # Each _*_INPUT_COLUMNS list is the single thing _records_to_frame projects to,
    # and it must stay the table's id candidates followed by its field-map source
    # columns — never hand-maintained. Pin the derivation so a field added to a map
    # (or an id spelling added) flows into the projection automatically; a drift
    # here would silently stop the processor reading a column it maps.
    assert _ANNOTATION_INPUT_COLUMNS == [
        *_ANNOTATION_ID_CANDIDATES,
        *_ANNOTATION_FIELDS.values(),
    ]
    assert _FEATURE_TABLE_INPUT_COLUMNS == [
        *_FEATURE_TABLE_ID_CANDIDATES,
        *_FEATURE_TABLE_FIELDS.values(),
    ]
    assert _LIBRARY_INPUT_COLUMNS == [
        *_LIBRARY_ID_CANDIDATES,
        *_LIBRARY_FIELDS.values(),
    ]


def test_records_to_frame_projects_to_only_the_kept_columns():
    # _records_to_frame keeps only the columns named in `keep` that a record
    # actually carries — in keep order — and drops everything else. This is what
    # stops a wide export (hundreds of unmapped columns) from being materialised:
    # here an unrelated 'junk' column must not appear in the frame.
    frame = _records_to_frame(
        [{"row ID": 1, "row m/z": 300.0, "junk": "x"}],
        _FEATURE_TABLE_INPUT_COLUMNS,
    )
    assert list(frame.columns) == ["row ID", "row m/z"]  # 'junk' dropped, keep order
    # A record carrying NONE of the kept columns yields a 0-column frame (not an
    # error), which _index_by_feature treats as "no id column" downstream.
    none_kept = _records_to_frame([{"junk": 1}], _FEATURE_TABLE_INPUT_COLUMNS)
    assert list(none_kept.columns) == []


def test_unmapped_columns_do_not_affect_output():
    # End-to-end mirror of the projection: adding columns the annotation merge does
    # not map to every input row must leave the output byte-identical, because those
    # columns are projected away before the merge. The feature-table noise uses a
    # per-sample intensity column (AbundanceProcessor's domain, never annotation-
    # mapped) plus an arbitrary token, so this stays valid as more feature-level
    # columns get mapped.
    base = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "a", "score": 0.5}],
        feature_table=[{"row ID": 1, "row m/z": 300.0, "row retention time": 5.0}],
        library=[{"#Scan#": 1, "Compound_Name": "g", "MQScore": 0.9}],
    )
    noisy = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "a", "score": 0.5, "x": "junk", "y": 999}
        ],
        feature_table=[{"row ID": 1, "row m/z": 300.0, "row retention time": 5.0,
                        "datafile:S1.mzML:area": 3.0, "unmapped": "junk"}],
        library=[{"#Scan#": 1, "Compound_Name": "g", "MQScore": 0.9, "extra": "z"}],
    )
    assert (
        AnnotationProcessor().process(noisy).annotations
        == AnnotationProcessor().process(base).annotations
    )


def test_io_container_defaults_are_empty_and_independent():
    # The dataclasses default to independent empty lists (field(default_factory)),
    # not a single shared mutable default.
    a, b = AnnotationInput(), AnnotationInput()
    assert a.annotations == a.feature_table == a.library == []
    assert a.annotations is not b.annotations
    assert AnnotationResult().annotations == []


def test_duplicate_feature_table_id_keeps_first_row():
    # The feature table is unscored; on a duplicate id the first row wins
    # (consistent with the tie-break used on the scored tables).
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "a", "score": 0.5}],
        feature_table=[
            {"row ID": 1, "row m/z": 100.0, "row retention time": 1.0},
            {"row ID": 1, "row m/z": 999.0, "row retention time": 9.0},  # loses
        ],
        library=[],
    )
    rows = AnnotationProcessor().process(inp).annotations
    row = {r["Feature ID"]: r for r in rows}[1]
    assert row["m/z"] == pytest.approx(100.0)
    assert row["RT (min)"] == pytest.approx(1.0)


@pytest.mark.parametrize("field_name", ["annotations", "feature_table", "library"])
def test_process_rejects_non_records_inputs(field_name):
    # The records-in contract is guarded on all three inputs: passing a DataFrame
    # (the thing records come from) raises a clear TypeError naming the field, not an
    # opaque failure deep inside pandas. The other two fields stay valid empty lists.
    kwargs: dict[str, Any] = {
        "annotations": [],
        "feature_table": [],
        "library": [],
    }
    kwargs[field_name] = pd.DataFrame([{"id": 1}])
    with pytest.raises(TypeError, match=f"{field_name} must be a list"):
        AnnotationProcessor().process(AnnotationInput(**kwargs))


def test_process_rejects_a_list_of_non_dicts():
    # A list whose elements aren't record dicts (here an int) is rejected with an
    # index-pointing message, not an opaque pandas failure.
    bad = [cast("dict[str, Any]", 42)]
    with pytest.raises(TypeError, match=r"annotations\[0\] must be a record dict"):
        AnnotationProcessor().process(
            AnnotationInput(annotations=bad, feature_table=[], library=[])
        )


def test_process_returns_records():
    result = AnnotationProcessor().process(_sample_input())
    assert isinstance(result, AnnotationResult)
    assert isinstance(result.annotations, list)
    assert all(isinstance(r, dict) for r in result.annotations)
    assert len(result.annotations) == 2


def test_output_has_exactly_the_schema_columns():
    result = AnnotationProcessor().process(_sample_input())
    for row in result.annotations:
        assert list(row.keys()) == list(ANNOTATION_COLUMNS)


def test_only_passthrough_fields_present():
    # No derived / interpretive / best-of columns should appear.
    result = AnnotationProcessor().process(_sample_input())
    row = result.annotations[0]
    for forbidden in (
        "Compound", "Adduct", "Molecular Formula", "Class",   # best-of merges
        "Is Alkaloid", "MSI", "Source",                       # interpretation
        "Genus Distribution", "Plant Part", "Extract",
    ):
        assert forbidden not in row


def test_passthrough_values():
    # f1 is annotated by both sources: every mapped field passes through from its
    # source table (feature table / annotations / GNPS library), and numeric
    # columns come out as float.
    result = AnnotationProcessor().process(_sample_input())
    by_id = {r["Feature ID"]: r for r in result.annotations}

    f1 = by_id[1]
    assert f1["m/z"] == pytest.approx(300.0870, abs=1e-4)      # feature table
    assert f1["RT (min)"] == pytest.approx(5.5, abs=1e-4)
    assert f1["Neutral Mass"] == pytest.approx(299.0797, abs=1e-4)
    assert isinstance(f1["Neutral Mass"], float)
    assert f1["Best Ion"] == "[M+H]+"
    assert f1["Feature m/z"] == pytest.approx(300.09)  # new full-export columns
    assert isinstance(f1["Feature m/z"], float)
    assert f1["Feature Area"] == pytest.approx(1000.0)
    assert f1["Molecular Network Cluster Size"] == pytest.approx(5.0)
    assert f1["Preferred Compound"] == "Skimmianine"
    assert f1["Preferred Score"] == pytest.approx(0.97)
    assert f1["Lipid Name"] == "LPC 18:3"
    assert f1["Score MZmine"] == pytest.approx(0.95)           # annotations
    assert f1["Precursor m/z (MZmine)"] == pytest.approx(300.0865)
    assert isinstance(f1["Precursor m/z (MZmine)"], float)
    assert f1["Score GNPS"] == pytest.approx(0.90)             # library
    assert f1["Precursor m/z (GNPS)"] == pytest.approx(300.0870)
    assert f1["Exact Mass (GNPS)"] == pytest.approx(299.0797)
    assert isinstance(f1["Exact Mass (GNPS)"], float)
    assert f1["Compound MZmine"] == "Skimmianine"
    assert f1["Compound GNPS"] == "Skimmianine"
    assert f1["SMILES MZmine"] == "COc1ccc2ccnc(OC)c2c1OC"
    assert f1["InChI MZmine"] == "InChI=1S/C14H13NO4"
    assert f1["InChIKey MZmine"] == "SFABWPFELYNUDO-UHFFFAOYSA-N"
    assert f1["Library Entry (MZmine)"] == "CCMSLIB00009999"
    assert f1["RT (MZmine)"] == pytest.approx(5.4)  # new annotations.csv columns
    assert isinstance(f1["RT (MZmine)"], float)
    assert f1["CAS (MZmine)"] == "123-45-6"
    assert f1["Method (MZmine)"] == "spectral_library_annotation"
    assert f1["USI (MZmine)"] == "mzspec:LIB:1"
    assert f1["Query USI (MZmine)"] == "mzspec:RUN:1"
    assert f1["SMILES GNPS"] == "COc1ccc2ccnc(OC)c2c1OC"
    assert f1["InChI GNPS"] == "InChI=1S/C14H13NO4/gnps"
    assert f1["InChIKey GNPS"] == "SFABWPFELYNUDO-UHFFFAOYSA-N"
    assert f1["Library Name (GNPS)"] == "GNPS-LIBRARY.mgf"
    assert f1["Library Entry (GNPS)"] == "CCMSLIB00000001"
    assert f1["Ion Mode (GNPS)"] == "Positive"
    assert f1["Library Quality (GNPS)"] == "Gold"
    assert f1["MZ Error ppm (GNPS)"] == pytest.approx(2.5)
    assert isinstance(f1["MZ Error ppm (GNPS)"], float)
    assert f1["Shared Peaks (GNPS)"] == pytest.approx(12.0)
    assert isinstance(f1["Shared Peaks (GNPS)"], float)
    assert f1["Mass Error Da (GNPS)"] == pytest.approx(0.0012)  # new GNPS columns
    assert isinstance(f1["Mass Error Da (GNPS)"], float)
    assert f1["Number of Hits (GNPS)"] == pytest.approx(3.0)
    assert f1["Library Class (GNPS)"] == pytest.approx(1.0)
    assert f1["Compound Source (GNPS)"] == "Crude"
    assert f1["InChIKey Planar (GNPS)"] == "SFABWPFELYNUDO"
    assert f1["Organism (GNPS)"] == "MSNLIB-POSITIVE"
    assert f1["NPClassifier Pathway"] == "Alkaloids"
    assert f1["NPClassifier Superclass"] == "Pseudoalkaloids"
    assert f1["NPClassifier Class"] == "Furoquinoline alkaloids"
    assert f1["Class (GNPS)"] == "Quinolines"

    # f2 has an annotation but no GNPS match, and lacks some feature-table
    # columns. The contract: an absent *numeric* field -> None, an absent *text*
    # field -> "" (blank), never a stray NaN.
    f2 = by_id[2]
    assert f2["Neutral Mass"] is None          # absent numeric -> None
    assert f2["Best Ion"] == ""                # absent text -> blank
    assert f2["Feature m/z"] is None           # absent full-export numeric -> None
    assert f2["Lipid Name"] == ""              # absent full-export text -> blank
    assert f2["Score MZmine"] == pytest.approx(0.80)
    assert f2["Precursor m/z (MZmine)"] is None   # absent in source -> None
    assert f2["RT (MZmine)"] is None          # absent annotation numeric -> None
    assert f2["CAS (MZmine)"] == ""           # absent annotation text -> blank
    assert f2["Method (MZmine)"] == ""
    assert f2["Score GNPS"] is None
    assert f2["Precursor m/z (GNPS)"] is None      # no GNPS match -> None
    assert f2["Exact Mass (GNPS)"] is None
    assert f2["Compound GNPS"] == ""
    assert f2["SMILES MZmine"] == ""
    assert f2["InChI MZmine"] == ""
    assert f2["InChIKey MZmine"] == ""
    assert f2["Library Entry (MZmine)"] == ""
    assert f2["SMILES GNPS"] == ""
    assert f2["InChI GNPS"] == ""
    assert f2["InChIKey GNPS"] == ""
    assert f2["Library Name (GNPS)"] == ""
    assert f2["Ion Mode (GNPS)"] == ""
    assert f2["Library Quality (GNPS)"] == ""
    assert f2["MZ Error ppm (GNPS)"] is None
    assert f2["Shared Peaks (GNPS)"] is None
    assert f2["Mass Error Da (GNPS)"] is None  # new GNPS numeric, unmatched -> None
    assert f2["Number of Hits (GNPS)"] is None
    assert f2["Compound Source (GNPS)"] == ""  # new GNPS text, unmatched -> blank
    assert f2["NPClassifier Superclass"] == ""


def test_present_table_missing_a_mapped_column_yields_blanks_not_error():
    # A source table that IS present and keyed (has an id column) but lacks some of
    # its mapped columns must contribute blanks for the absent ones, not raise. Here
    # the feature table carries 'row m/z' but not 'row retention time' / 'neutral M
    # mass' / 'best ion'. This isolates the _aligned_column "column absent -> NA"
    # path (the full-width fixture test covers it at integration scale).
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "a", "score": 0.5}],
        feature_table=[{"row ID": 1, "row m/z": 123.0}],
        library=[],
    )
    row = AnnotationProcessor().process(inp).annotations[0]
    assert row["m/z"] == pytest.approx(123.0)  # the one present mapped column
    assert row["RT (min)"] is None             # absent numeric -> None
    assert row["Neutral Mass"] is None
    assert row["Best Ion"] == ""               # absent text -> blank


def test_feature_table_augmentation_columns_pass_through():
    # The feature-table block carries MZmine feature-level augmentation columns from
    # whichever feature table is supplied: the reformatted GNPS export's ion-identity
    # block ("correlation group ID" / ...) and the full MZmine export's families
    # ("charge" / "alignment_scores:rate" / "ion_identities:..." / ...). One row here
    # carries both conventions' source columns so every mapping is pinned at once.
    # Numeric columns (counts / rates / masses / scores) come out float; the id-,
    # group-, network- and ion-identity labels stay text.
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "a", "score": 0.5}],
        feature_table=[{
            "row ID": 1,
            # reformatted GNPS export columns
            "correlation group ID": 12, "annotation network number": 7,
            "partners": "40;39", "identified by n=": 2,
            # full MZmine export columns
            "charge": 1, "fragment_scans": 3, "alignment_scores:rate": 0.75,
            "feature_group": 5, "molecular_networking:net_cluster_id": 156,
            "molecular_networking:net_community_id": -1,
            "ion_identities:ion_identities": "[M+H-H2O]+",
            "ion_identities:neutral_mass": 597.24318,
            "spectral_db_matches:similarity_score": 0.973,
        }],
        library=[],
    )
    row = AnnotationProcessor().process(inp).annotations[0]
    # numeric columns -> float
    assert isinstance(row["Charge"], float) and row["Charge"] == pytest.approx(1.0)
    assert row["MS2 Scans"] == pytest.approx(3.0)
    assert row["Alignment Rate"] == pytest.approx(0.75)
    assert row["Identified By N"] == pytest.approx(2.0)
    assert row["Ion Identity Neutral Mass"] == pytest.approx(597.24318)
    assert row["MZmine Match Score"] == pytest.approx(0.973)
    # text columns -> str (an integer-valued cell renders without the ".0")
    assert row["Correlation Group ID"] == "12"
    assert row["Annotation Network Number"] == "7"
    assert row["Partners"] == "40;39"
    assert row["Feature Group"] == "5"
    assert row["Molecular Network Cluster"] == "156"
    assert row["Molecular Network Community"] == "-1"
    assert row["Ion Identity"] == "[M+H-H2O]+"


def test_feature_table_augmentation_columns_blank_when_absent():
    # A feature table that carries none of the augmentation columns (e.g. a minimal
    # export) leaves every one blank — numeric -> None, text -> "" — never a crash.
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "a", "score": 0.5}],
        feature_table=[{"row ID": 1, "row m/z": 100.0}],
        library=[],
    )
    row = AnnotationProcessor().process(inp).annotations[0]
    for col in ("Charge", "MS2 Scans", "Alignment Rate", "Identified By N",
                "Ion Identity Neutral Mass", "MZmine Match Score"):
        assert row[col] is None, col
    for col in ("Correlation Group ID", "Annotation Network Number", "Partners",
                "Feature Group", "Molecular Network Cluster",
                "Molecular Network Community", "Ion Identity"):
        assert row[col] == "", col


def test_text_values_pass_through_verbatim_including_whitespace_and_newlines():
    # Text columns are a pure passthrough: surrounding whitespace and embedded
    # newlines (real exports carry multi-line InChI / name cells) must be preserved
    # exactly, not stripped or normalised.
    inp = AnnotationInput(
        annotations=[{
            "id": 1,
            "compound_name": "  Skimmianine  ",      # surrounding whitespace kept
            "score": 0.5,
            "inchi": "InChI=1S/line1\nline2",         # embedded newline kept
        }],
        feature_table=[],
        library=[],
    )
    row = AnnotationProcessor().process(inp).annotations[0]
    assert row["Compound MZmine"] == "  Skimmianine  "
    assert row["InChI MZmine"] == "InChI=1S/line1\nline2"


def test_keeps_best_scoring_duplicate_annotation():
    # Two annotations for the same feature: the higher score is kept.
    inp = _sample_input()
    inp.annotations.append(
        {"id": 1, "compound_name": "Lower match", "adduct": "[M+H]+",
         "score": 0.10, "mol_formula": "CX"}
    )
    result = AnnotationProcessor().process(inp)
    f1 = {r["Feature ID"]: r for r in result.annotations}[1]
    assert f1["Compound MZmine"] == "Skimmianine"
    assert f1["Score MZmine"] == pytest.approx(0.95)


def test_tied_scores_keep_first_in_input_order():
    # Two annotations for one feature with equal scores: the stable sort keeps
    # the first in input order, so the result is deterministic.
    inp = AnnotationInput(
        annotations=[
            {"id": 7, "compound_name": "First", "score": 0.80},
            {"id": 7, "compound_name": "Second", "score": 0.80},
        ],
        feature_table=[],
        library=[],
    )
    result = AnnotationProcessor().process(inp)
    f7 = {r["Feature ID"]: r for r in result.annotations}[7]
    assert f7["Compound MZmine"] == "First"


def test_gnps_only_feature_without_feature_table_row():
    # A feature annotated only by GNPS and absent from the feature table is
    # still included, with blank m/z / RT.
    inp = _sample_input()
    inp.library.append(
        {"#Scan#": 99, "Compound_Name": "Mystery", "MQScore": 0.88,
         "Adduct": "[M+H]+", "molecular_formula": "C10H10",
         "npclassifier_pathway": "", "npclassifier_class": "",
         "superclass": "", "class": "", "subclass": ""}
    )
    result = AnnotationProcessor().process(inp)
    by_id = {r["Feature ID"]: r for r in result.annotations}
    assert 99 in by_id
    assert by_id[99]["Compound GNPS"] == "Mystery"
    assert by_id[99]["m/z"] is None


def test_gnps_fields_pass_through_even_when_compound_name_is_blank():
    # A GNPS library row can legitimately carry an adduct / taxonomy / library
    # entry with a *blank* compound name — the match is real, the name just isn't
    # populated. Every other GNPS field must still pass through on that feature,
    # not be suppressed because the compound happens to be empty. (This is the
    # case that makes "Compound GNPS is non-blank" the wrong proxy for "GNPS
    # matched"; the fixture integration tests key off the input id set instead.)
    inp = AnnotationInput(
        annotations=[],
        feature_table=[],
        library=[{"#Scan#": 1, "Compound_Name": "", "MQScore": 0.9,
                  "Adduct": "[M+H]+", "LibraryName": "GNPS-LIB.mgf"}],
    )
    row = AnnotationProcessor().process(inp).annotations[0]
    assert row["Feature ID"] == 1          # GNPS matched the feature
    assert row["Compound GNPS"] == ""      # ...but with no compound name
    assert row["Adduct GNPS"] == "[M+H]+"  # other GNPS fields still pass through
    assert row["Library Name (GNPS)"] == "GNPS-LIB.mgf"


def test_empty_input_yields_no_annotations():
    result = AnnotationProcessor().process(
        AnnotationInput(
            annotations=[],
            feature_table=[{"row ID": 1, "row m/z": 1.0,
                            "row retention time": 1.0}],
            library=[],
        )
    )
    assert result.annotations == []


def test_fully_empty_input_yields_no_annotations():
    # All three tables empty: no annotated features, so an empty list — not a
    # crash on the empty frames.
    assert AnnotationProcessor().process(AnnotationInput()).annotations == []


def test_populated_table_without_any_id_column_contributes_nothing():
    # A non-empty table that carries none of its id-candidate columns has no
    # usable key, so _index_by_feature returns None and the table contributes no
    # features — without raising. Here the annotations rows lack id/row ID/
    # featureID/#Scan# entirely, so only the GNPS-matched feature is emitted. The
    # empty-frame path (no columns at all) is covered by the empty-input tests.
    inp = AnnotationInput(
        annotations=[
            {"compound_name": "no-id-1", "score": 0.9},
            {"compound_name": "no-id-2", "score": 0.8},
        ],
        feature_table=[],
        library=[{"#Scan#": 1, "Compound_Name": "GN", "MQScore": 0.9}],
    )
    result = AnnotationProcessor().process(inp)
    ids = [r["Feature ID"] for r in result.annotations]
    assert ids == [1]  # the id-less annotations contribute nothing
    assert result.annotations[0]["Compound MZmine"] == ""  # no annotation matched


def test_all_tables_populated_but_none_has_an_id_column():
    # Every table is non-empty yet none carries an id-candidate column: there is
    # no feature to key on anywhere, so the result is empty rather than a crash.
    inp = AnnotationInput(
        annotations=[{"compound_name": "a", "score": 0.5}],
        feature_table=[{"row m/z": 100.0, "row retention time": 1.0}],
        library=[{"Compound_Name": "g", "MQScore": 0.9}],
    )
    assert AnnotationProcessor().process(inp).annotations == []


def test_feature_ids_sorted_numerically():
    # Numeric ids should sort as numbers, not lexically ("10" before "2").
    inp = AnnotationInput(
        annotations=[
            {"id": 10, "compound_name": "c10", "score": 0.5},
            {"id": 2, "compound_name": "c2", "score": 0.5},
            {"id": 1, "compound_name": "c1", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    ids = [r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations]
    assert ids == [1, 2, 10]


def test_mixed_id_types_do_not_raise():
    # A generic caller might supply mixed int/str ids; sorting must not crash.
    inp = AnnotationInput(
        annotations=[
            {"id": 2, "compound_name": "num", "score": 0.5},
            {"id": "alpha", "compound_name": "txt", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    result = AnnotationProcessor().process(inp)
    ids = [r["Feature ID"] for r in result.annotations]
    assert set(ids) == {2, "alpha"}       # numbers sort before text
    assert ids[0] == 2


def test_ids_merge_across_mismatched_types():
    # The same feature supplied as int in one table and str in another (e.g. a
    # DB source vs. a plain CSV reader) must merge into one row, not split.
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "MZ", "score": 0.5},
        ],
        feature_table=[
            {"row ID": "1", "row m/z": 300.0, "row retention time": 5.0},
        ],
        library=[
            {"#Scan#": 1.0, "Compound_Name": "GN", "MQScore": 0.9},
        ],
    )
    result = AnnotationProcessor().process(inp)
    assert len(result.annotations) == 1
    row = result.annotations[0]
    assert row["Feature ID"] == 1
    assert row["Compound MZmine"] == "MZ"      # from annotations (int id)
    assert row["Compound GNPS"] == "GN"        # from library (float id)
    assert row["m/z"] == pytest.approx(300.0)  # from feature table (str id)


def test_each_annotation_id_candidate_column_is_recognised():
    # The id column may be spelled any of several ways per table. Every candidate
    # must resolve, not just the first — the fixtures and the other tests only
    # ever use the first ("id"), so without this a reorder or typo in the
    # candidate list could silently drop a supported input shape.
    for col in _ANNOTATION_ID_CANDIDATES:
        inp = AnnotationInput(
            annotations=[{col: 5, "compound_name": "a", "score": 0.5}],
            feature_table=[],
            library=[],
        )
        rows = AnnotationProcessor().process(inp).annotations
        assert [r["Feature ID"] for r in rows] == [5], col
        assert rows[0]["Compound MZmine"] == "a", col


def test_each_feature_table_id_candidate_column_is_recognised():
    # Same for the feature table's id spellings. Pair each with an annotation on
    # the same feature (the feature table alone annotates nothing) and check the
    # m/z is pulled across, proving the row was matched on that id column.
    for col in _FEATURE_TABLE_ID_CANDIDATES:
        inp = AnnotationInput(
            annotations=[{"id": 5, "compound_name": "a", "score": 0.5}],
            feature_table=[{col: 5, "row m/z": 123.0, "row retention time": 1.0}],
            library=[],
        )
        rows = AnnotationProcessor().process(inp).annotations
        assert len(rows) == 1, col
        assert rows[0]["m/z"] == pytest.approx(123.0), col


def test_each_library_id_candidate_column_is_recognised():
    # Same for the library's id spellings (#Scan# / scan / Scan / feature_id).
    for col in _LIBRARY_ID_CANDIDATES:
        inp = AnnotationInput(
            annotations=[],
            feature_table=[],
            library=[{col: 5, "Compound_Name": "g", "MQScore": 0.9}],
        )
        rows = AnnotationProcessor().process(inp).annotations
        assert [r["Feature ID"] for r in rows] == [5], col
        assert rows[0]["Compound GNPS"] == "g", col


def test_id_candidate_precedence_first_present_wins():
    # When a table carries more than one candidate column, the first in the
    # table's candidate list is the key and the others are ignored. Each table
    # has its own order, so check all three.
    # annotations: "id" precedes "row ID"
    ann = AnnotationProcessor().process(
        AnnotationInput(annotations=[
            {"id": 1, "row ID": 99, "compound_name": "a", "score": 0.5}
        ])
    ).annotations
    assert [r["Feature ID"] for r in ann] == [1]
    # feature_table: "row ID" precedes "id" — match on row ID=1, not id=99
    feat = AnnotationProcessor().process(
        AnnotationInput(
            annotations=[{"id": 1, "compound_name": "a", "score": 0.5}],
            feature_table=[
                {"row ID": 1, "id": 99, "row m/z": 5.0, "row retention time": 1.0}
            ],
        )
    ).annotations
    assert len(feat) == 1
    assert feat[0]["m/z"] == pytest.approx(5.0)
    # library: "#Scan#" precedes "scan"
    lib = AnnotationProcessor().process(
        AnnotationInput(library=[
            {"#Scan#": 1, "scan": 99, "Compound_Name": "g", "MQScore": 0.9}
        ])
    ).annotations
    assert [r["Feature ID"] for r in lib] == [1]


def test_numeric_string_values_coerce_in_numeric_columns():
    # A generic caller (e.g. a plain csv.DictReader) supplies every cell as a
    # string. Numeric output columns must still come out as floats, not strings —
    # the documented records-in contract covers string inputs.
    inp = AnnotationInput(
        annotations=[{"id": "1", "compound_name": "MZ", "score": "0.95"}],
        feature_table=[
            {"row ID": "1", "row m/z": "300.0870", "row retention time": "5.5"}
        ],
        library=[{"#Scan#": "1", "Compound_Name": "GN", "MQScore": "0.90"}],
    )
    row = AnnotationProcessor().process(inp).annotations[0]
    assert row["m/z"] == pytest.approx(300.0870, abs=1e-4)
    assert isinstance(row["m/z"], float)
    assert row["RT (min)"] == pytest.approx(5.5)
    assert row["Score MZmine"] == pytest.approx(0.95)
    assert isinstance(row["Score MZmine"], float)
    assert row["Score GNPS"] == pytest.approx(0.90)


def _cross_type_same_id_result(rows: list[dict]) -> dict:
    # Run the processor over a single annotations table and return its one row.
    result = AnnotationProcessor().process(
        AnnotationInput(annotations=rows, feature_table=[], library=[])
    )
    assert len(result.annotations) == 1   # the two rows collapsed into one feature
    return result.annotations[0]


def test_cross_type_same_id_keeps_highest_score():
    # Two rows for the SAME feature supplied with different id *types* (int 1 and str
    # "1") and different scores must collapse to one feature, the higher score winning.
    # The winner is second in input order, so this also pins the dedup-stage order:
    # scoring sorts the raw rows *before* ids are canonicalised, so the cross-type pair
    # is still two distinct ids when the best is chosen. Wrong order -> the loser wins.
    row = _cross_type_same_id_result(
        [
            {"id": "1", "compound_name": "LOW_str", "score": 0.10},
            {"id": 1, "compound_name": "HIGH_int", "score": 0.90},
        ]
    )
    assert row["Feature ID"] == 1
    assert row["Compound MZmine"] == "HIGH_int"
    assert row["Score MZmine"] == pytest.approx(0.90)


def test_cross_type_same_id_winner_is_independent_of_input_order():
    # Same as above with the input order reversed (higher score now first): the
    # winner must be unchanged, proving the pick is score-driven, not positional.
    row = _cross_type_same_id_result(
        [
            {"id": 1, "compound_name": "HIGH_int", "score": 0.90},
            {"id": "1", "compound_name": "LOW_str", "score": 0.10},
        ]
    )
    assert row["Feature ID"] == 1
    assert row["Compound MZmine"] == "HIGH_int"
    assert row["Score MZmine"] == pytest.approx(0.90)


def test_both_sources_merge_into_single_row():
    # A feature annotated by BOTH MZmine and GNPS yields one row carrying both
    # sources' passthrough values side by side.
    inp = AnnotationInput(
        annotations=[
            {"id": 5, "compound_name": "MZname", "adduct": "[M+H]+",
             "score": 0.7, "precursor_mz": 123.40, "mol_formula": "C5H5"},
        ],
        feature_table=[
            {"row ID": 5, "row m/z": 123.45, "row retention time": 2.0},
        ],
        library=[
            {"#Scan#": 5, "Compound_Name": "GNname", "MQScore": 0.6,
             "Precursor_MZ": 123.50, "ExactMass": 122.49,
             "Adduct": "[M+Na]+", "molecular_formula": "C5H5"},
        ],
    )
    result = AnnotationProcessor().process(inp)
    assert len(result.annotations) == 1
    row = result.annotations[0]
    assert row["Compound MZmine"] == "MZname"
    assert row["Compound GNPS"] == "GNname"
    assert row["Adduct MZmine"] == "[M+H]+"
    assert row["Adduct GNPS"] == "[M+Na]+"
    assert row["Score MZmine"] == pytest.approx(0.7)
    assert row["Score GNPS"] == pytest.approx(0.6)
    # Precursor m/z comes from each source independently (MZmine's precursor_mz and
    # GNPS's Precursor_MZ are distinct columns with distinct values, not merged);
    # exact mass is GNPS-only.
    assert row["Precursor m/z (MZmine)"] == pytest.approx(123.40)
    assert row["Precursor m/z (GNPS)"] == pytest.approx(123.50)
    assert row["Exact Mass (GNPS)"] == pytest.approx(122.49)


def test_all_nan_score_column_does_not_raise():
    # Every annotation for a feature has a missing score: dedup must still pick
    # a single deterministic row rather than crash on the sort.
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "first", "score": None},
            {"id": 1, "compound_name": "second", "score": None},
        ],
        feature_table=[],
        library=[],
    )
    result = AnnotationProcessor().process(inp)
    assert len(result.annotations) == 1
    assert result.annotations[0]["Compound MZmine"] == "first"


def test_scored_table_without_its_score_column_keeps_first_row_per_id():
    # _index_by_feature documents that a *scored* source table which is keyed but
    # carries no score column AT ALL (not merely blank scores) skips scoring and keeps
    # the first row per id — the same fallback as the unscored feature table. Every
    # other test and fixture supplies "score" whenever it supplies an id, so this is
    # the only case that drives the score_col-absent path. (Line/branch coverage hides
    # the gap: the condition's false arc is already taken via the unscored feature
    # table, and coverage.py doesn't split the `and` short-circuit — so this is a
    # missing *scenario*, not a missing line.)
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "first"},   # no "score" key on either row
            {"id": 1, "compound_name": "second"},  # same feature; loses to first
        ],
        feature_table=[],
        library=[],
    )
    rows = AnnotationProcessor().process(inp).annotations
    assert len(rows) == 1  # collapsed to one feature, no raise
    assert rows[0]["Feature ID"] == 1
    assert rows[0]["Compound MZmine"] == "first"  # first row per id kept
    assert rows[0]["Score MZmine"] is None  # absent score column -> blank


def test_blank_id_is_dropped_not_crashed():
    # A blank id cell (NaN from pandas, or None) is not a usable feature id. It
    # must be dropped rather than crash the merge or collapse every blank-id row
    # into one bogus feature.
    inp = AnnotationInput(
        annotations=[
            {"id": float("nan"), "compound_name": "ghost", "score": 0.5},
            {"id": None, "compound_name": "ghost2", "score": 0.5},
            {"id": "nan", "compound_name": "ghost3", "score": 0.5},  # CSV blank
            {"id": 1, "compound_name": "real", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    result = AnnotationProcessor().process(inp)
    ids = [r["Feature ID"] for r in result.annotations]
    assert ids == [1]


def test_pandas_na_id_from_object_column_roundtrip_is_dropped():
    # End-to-end via the documented records boundary: an object-dtype id column
    # holding pd.NA survives to_dict("records") (unlike nullable Int64, which
    # pandas coerces to None), so the blank reaches the processor as pd.NA. It
    # must still drop, leaving only the real features.
    frame = pd.DataFrame(
        {
            "id": pd.array([1, pd.NA, 2], dtype=object),
            "compound_name": ["a", "ghost", "b"],
            "score": [0.5, 0.9, 0.7],
        }
    )
    # to_dict("records") is typed list[dict[Hashable, Any]]; the records boundary
    # wants str keys. The frame's columns are all str, so narrow it (as the
    # fixtures loader does).
    records = cast("list[dict[str, Any]]", frame.to_dict("records"))
    inp = AnnotationInput(annotations=records, feature_table=[], library=[])
    ids = [r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations]
    assert ids == [1, 2]


def test_non_numeric_score_prefers_numeric_winner():
    # A score column mixing real numbers with non-numeric junk must still keep
    # the genuine numeric best, not sort lexically. Non-numeric scores coerce to
    # NaN and lose to any real number.
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "junk", "score": "high"},
            {"id": 1, "compound_name": "winner", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    result = AnnotationProcessor().process(inp)
    f1 = {r["Feature ID"]: r for r in result.annotations}[1]
    assert f1["Compound MZmine"] == "winner"


def test_infinite_score_loses_to_a_real_number():
    # A ``±inf`` score is not a usable score: ``to_numeric`` would parse it, which
    # without a guard lets "inf" beat every finite score (and "-inf" lose to all).
    # Both must be treated as missing, so the genuine numeric row wins regardless
    # of input order.
    for order in (
        [
            {"id": 1, "compound_name": "infrow", "score": "inf"},
            {"id": 1, "compound_name": "winner", "score": 0.5},
        ],
        [
            {"id": 1, "compound_name": "winner", "score": 0.5},
            {"id": 1, "compound_name": "infrow", "score": "inf"},
        ],
        [
            {"id": 1, "compound_name": "neginfrow", "score": "-inf"},
            {"id": 1, "compound_name": "winner", "score": 0.5},
        ],
    ):
        inp = AnnotationInput(annotations=order, feature_table=[], library=[])
        rows = AnnotationProcessor().process(inp).annotations
        f1 = {r["Feature ID"]: r for r in rows}[1]
        assert f1["Compound MZmine"] == "winner"
        assert f1["Score MZmine"] == pytest.approx(0.5)


def test_all_infinite_scores_keep_first_deterministically():
    # When every score for a feature is non-finite, they all tie as missing and
    # the stable sort keeps the first in input order; the emitted score is None,
    # never ``inf``.
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "first", "score": "inf"},
            {"id": 1, "compound_name": "second", "score": "inf"},
        ],
        feature_table=[],
        library=[],
    )
    f1 = {r["Feature ID"]: r for r in AnnotationProcessor().process(inp).annotations}[1]
    assert f1["Compound MZmine"] == "first"
    assert f1["Score MZmine"] is None


def test_infinite_numeric_value_becomes_none_not_inf():
    # A non-finite value in a numeric output column (here an ``inf`` m/z) must be
    # emitted as None, not leaked through as ``inf``.
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "a", "score": 0.5}],
        feature_table=[
            {"row ID": 1, "row m/z": float("inf"), "row retention time": 1.0}
        ],
        library=[],
    )
    f1 = {r["Feature ID"]: r for r in AnnotationProcessor().process(inp).annotations}[1]
    assert f1["m/z"] is None
    assert f1["RT (min)"] == pytest.approx(1.0)


def test_numeric_column_emits_float_never_bool():
    # bool is an int subclass, so a True/False landing in a numeric column would
    # pass to_numeric (True -> 1.0) and, without an explicit float cast, leak the
    # raw bool through. A numeric column is strictly float | None, so the value
    # must come out as 1.0 (a real float), not True.
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "x", "score": True}],
        feature_table=[],
        library=[],
    )
    score = AnnotationProcessor().process(inp).annotations[0]["Score MZmine"]
    assert score == pytest.approx(1.0)
    assert isinstance(score, float)
    assert not isinstance(score, bool)


def test_all_non_numeric_scores_keep_first_deterministically():
    # When no score parses as a number, every row ties (all NaN) and the stable
    # sort keeps the first in input order — never a lexical "low" > "high" pick.
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "first", "score": "high"},
            {"id": 1, "compound_name": "second", "score": "low"},
        ],
        feature_table=[],
        library=[],
    )
    result = AnnotationProcessor().process(inp)
    f1 = {r["Feature ID"]: r for r in result.annotations}[1]
    assert f1["Compound MZmine"] == "first"


def test_feature_table_only_feature_is_excluded():
    # The output is the union of features annotated by MZmine OR GNPS. A feature
    # present only in the feature table (annotated by neither source) is not an
    # annotation and must not appear.
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": "annotated", "score": 0.5}],
        feature_table=[
            {"row ID": 1, "row m/z": 1.0, "row retention time": 1.0},
            {"row ID": 42, "row m/z": 9.9, "row retention time": 2.0},
        ],
        library=[],
    )
    result = AnnotationProcessor().process(inp)
    ids = {r["Feature ID"] for r in result.annotations}
    assert ids == {1}


def test_large_integer_id_keeps_full_precision():
    # Ids beyond 2**53 must not be rounded through float. Supplied as int or as
    # the string a CSV reader would yield, the id round-trips exactly and the
    # two forms merge into one feature.
    big = 9007199254740993  # 2**53 + 1, not representable as float
    inp = AnnotationInput(
        annotations=[{"id": big, "compound_name": "MZ", "score": 0.5}],
        feature_table=[],
        library=[{"#Scan#": str(big), "Compound_Name": "GN", "MQScore": 0.9}],
    )
    result = AnnotationProcessor().process(inp)
    assert len(result.annotations) == 1
    row = result.annotations[0]
    assert row["Feature ID"] == big
    assert row["Compound MZmine"] == "MZ"
    assert row["Compound GNPS"] == "GN"


def test_large_integer_ids_sort_in_exact_numeric_order():
    # Two ids differing only beyond 2**53 must still come out in numeric order.
    # Routing the sort key through float would collapse them to one key and leave
    # their order to chance; the key keeps ints exact so ascending is guaranteed.
    lo = 9007199254740992  # 2**53
    hi = 9007199254740993  # 2**53 + 1
    inp = AnnotationInput(
        annotations=[
            {"id": hi, "compound_name": "hi", "score": 0.5},
            {"id": lo, "compound_name": "lo", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    ids = [r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations]
    assert ids == [lo, hi]


def test_mixed_integer_and_float_ids_keep_their_type():
    # When one table carries both integer-valued ids and a genuinely non-integer
    # id (e.g. 1.5), the integer ids must still come out as int — not promoted to
    # float by pandas inferring a single float dtype for the id set. The merge key
    # was always correct; this pins the *emitted* Feature ID type.
    inp = AnnotationInput(
        annotations=[
            {"id": 1.5, "compound_name": "half", "score": 0.5},
            {"id": -3, "compound_name": "neg", "score": 0.5},
            {"id": 4, "compound_name": "four", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    by_id = {r["Feature ID"]: r for r in AnnotationProcessor().process(inp).annotations}
    assert isinstance(by_id[-3]["Feature ID"], int)
    assert isinstance(by_id[4]["Feature ID"], int)
    assert isinstance(by_id[1.5]["Feature ID"], float)


def test_large_integer_id_keeps_precision_despite_float_sibling():
    # A >2**53 integer id sharing a table with a non-integer id must still keep
    # full precision. Without object-dtype handling pandas would infer float64 for
    # the id set and round 9007199254740993 to ...992.0.
    big = 9007199254740993  # 2**53 + 1
    inp = AnnotationInput(
        annotations=[
            {"id": big, "compound_name": "big", "score": 0.5},
            {"id": 1.5, "compound_name": "half", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    ids = {r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations}
    assert big in ids  # exact, not 9007199254740992.0


def test_feature_id_zero_is_a_real_feature():
    # id 0 is a valid feature id and must not be confused with a missing/blank id
    # (the missing check is `is None` / NaN, not falsiness).
    inp = AnnotationInput(
        annotations=[{"id": 0, "compound_name": "zero", "score": 0.5}],
        feature_table=[],
        library=[],
    )
    ids = [r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations]
    assert ids == [0]


def test_process_is_idempotent_and_does_not_mutate_input():
    # Calling process twice yields equal output and leaves the input dataclass
    # untouched — a processor should be a pure function of its input.
    original = [{"id": 1, "compound_name": "a", "score": 0.5}]
    inp = AnnotationInput(annotations=[dict(original[0])], feature_table=[], library=[])
    proc = AnnotationProcessor()
    first = proc.process(inp).annotations
    second = proc.process(inp).annotations
    assert first == second
    assert inp.annotations == original  # input not mutated


def test_to_text_renders_values_sensibly():
    # Blanks (None / NaN) become ""; an integer-valued float drops its trailing
    # ".0" (so a stray numeric in a text column reads like a feature id would),
    # non-integer floats and plain strings stringify as-is, and non-finite floats
    # become "".
    assert _to_text(None) == ""
    assert _to_text(float("nan")) == ""
    assert _to_text(float("inf")) == ""
    assert _to_text(1.0) == "1"
    assert _to_text(1.5) == "1.5"
    assert _to_text("Skimmianine") == "Skimmianine"


def test_stray_numeric_text_value_has_no_float_artifact():
    # A numeric value landing in a text output column (e.g. a compound name read
    # as a number) must not leak a "1.0"-style artifact — it renders as "1".
    inp = AnnotationInput(
        annotations=[{"id": 1, "compound_name": 1.0, "score": 0.5}],
        feature_table=[],
        library=[],
    )
    row = AnnotationProcessor().process(inp).annotations[0]
    assert row["Compound MZmine"] == "1"


def test_to_text_survives_values_whose_na_check_raises():
    # pd.isna on an array-like returns an array, whose truthiness raises; _to_text
    # must swallow that and stringify the value rather than propagate the error.
    assert _to_text(np.array([1, 2])) == "[1 2]"


def test_text_feature_id_passes_through_verbatim():
    # A records-in library sees ids from JSON/DB sources that are genuine text,
    # not numeric strings (e.g. "FT_001", a UUID). Such an id is not parsed to a
    # number: it stays a str in the emitted Feature ID, and still merges the same
    # feature across all three tables into one row.
    inp = AnnotationInput(
        annotations=[{"id": "FT_001", "compound_name": "MZ", "score": 0.5}],
        feature_table=[
            {"row ID": "FT_001", "row m/z": 300.0, "row retention time": 5.0}
        ],
        library=[{"#Scan#": "FT_001", "Compound_Name": "GN", "MQScore": 0.9}],
    )
    result = AnnotationProcessor().process(inp)
    assert len(result.annotations) == 1
    row = result.annotations[0]
    assert row["Feature ID"] == "FT_001"
    assert isinstance(row["Feature ID"], str)  # verbatim, not coerced to a number
    assert row["Compound MZmine"] == "MZ"      # annotations matched
    assert row["Compound GNPS"] == "GN"        # library matched
    assert row["m/z"] == pytest.approx(300.0)  # feature table matched


def test_best_scoring_rows_from_both_sources_compose_in_one_row():
    # A feature with TWO annotation rows AND TWO library rows. Each source's dedup
    # is tested in isolation elsewhere; this pins that they compose in one
    # process() call — the output pairs the MZmine winner with the GNPS winner,
    # independently (the higher score of each source, not the same rank in both).
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "MZ_low", "score": 0.1},
            {"id": 1, "compound_name": "MZ_high", "score": 0.9},
        ],
        feature_table=[],
        library=[
            {"#Scan#": 1, "Compound_Name": "GN_low", "MQScore": 0.2},
            {"#Scan#": 1, "Compound_Name": "GN_high", "MQScore": 0.8},
        ],
    )
    result = AnnotationProcessor().process(inp)
    assert len(result.annotations) == 1
    row = result.annotations[0]
    assert row["Compound MZmine"] == "MZ_high"
    assert row["Score MZmine"] == pytest.approx(0.9)
    assert row["Compound GNPS"] == "GN_high"
    assert row["Score GNPS"] == pytest.approx(0.8)


def test_annotation_result_equality_is_by_annotations():
    # AnnotationResult is a dataclass, so two results compare equal iff their
    # annotations are equal. Locks the value-equality in so a future refactor that
    # sets eq=False or reorders fields can't silently break callers comparing results.
    assert AnnotationResult(annotations=[{"Feature ID": 1}]) == AnnotationResult(
        annotations=[{"Feature ID": 1}]
    )
    assert AnnotationResult(annotations=[{"Feature ID": 1}]) != AnnotationResult(
        annotations=[{"Feature ID": 2}]
    )


def test_by_id_keys_records_by_feature_id():
    # by_id is sugar for {r["Feature ID"]: r for r in ...}; each id maps to its record.
    result = AnnotationProcessor().process(_sample_input())
    by_id = result.by_id
    assert set(by_id) == {1, 2}
    assert by_id[1]["Compound MZmine"] == "Skimmianine"
    assert by_id[2]["Score MZmine"] == pytest.approx(0.80)
    # It returns the same record objects that are in annotations (not copies).
    assert by_id[1] is result.annotations[0]


def test_by_id_is_empty_for_empty_result():
    assert AnnotationResult().by_id == {}


def test_by_id_raises_on_record_missing_feature_id():
    # by_id keys on record["Feature ID"]; a record lacking it raises KeyError.
    result = AnnotationResult(annotations=[{"Compound MZmine": "x"}])
    with pytest.raises(KeyError):
        _ = result.by_id


def test_by_id_reflects_current_annotations_not_a_cached_snapshot():
    # Built fresh on each access, so editing annotations is reflected rather than
    # serving a stale cache.
    result = AnnotationResult(annotations=[{"Feature ID": 1, "Compound MZmine": "a"}])
    assert set(result.by_id) == {1}
    result.annotations.append({"Feature ID": 2, "Compound MZmine": "b"})
    assert set(result.by_id) == {1, 2}  # not {1} from a cached first call


def test_by_id_collapses_duplicate_feature_ids_keeping_last():
    # A caller can edit the list to repeat an id; by_id keeps the last for it
    # (plain dict-comprehension behaviour), one entry per distinct id.
    result = AnnotationResult(
        annotations=[
            {"Feature ID": 1, "Compound MZmine": "first"},
            {"Feature ID": 1, "Compound MZmine": "last"},
        ]
    )
    assert set(result.by_id) == {1}
    assert result.by_id[1]["Compound MZmine"] == "last"
