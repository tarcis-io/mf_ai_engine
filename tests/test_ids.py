"""Tests for feature-id canonicalisation in ``processors/_ids.py``.

``_canonical_id`` / ``_sort_key`` / ``_MISSING_ID`` are the shared contract both
processors key features on, so they are exercised here directly — mirroring
``test_records.py`` for the sibling ``_records.py`` module. Several cases also run
``AnnotationProcessor`` to confirm the canonical key drives the end-to-end merge:
the processor is the vehicle, but the subject under test is the id contract.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf_ai_engine.processors._ids import _MISSING_ID, _canonical_id, _sort_key
from mf_ai_engine.processors.annotation import AnnotationInput, AnnotationProcessor


def test_string_id_numeric_parse_surface_is_whatever_int_float_accept():
    # String ids are parsed with Python's int()/float(), so the accepted surface is
    # every spelling those builtins take (zero-padded, scientific, signed, spaced,
    # underscored, bare dot, non-ASCII digits). Each must collapse onto the same
    # number AND merge with that id supplied numerically elsewhere — so a caller with
    # zero-padded codes sees distinct ids merge: a documented decision, not an
    # accident. A genuinely non-numeric id ("FT_001") is unaffected. See _canonical_id.
    cases = (
        (" 1 ", 1),        # surrounding whitespace (e.g. a padded CSV cell)
        ("007", 7),        # zero-padded code
        ("+7", 7),         # leading sign
        ("-3", -3),
        ("1_000", 1000),   # digit underscores (PEP 515)
        ("1e3", 1000),     # scientific notation -> integer-valued -> int
        ("1.5e1", 15),     # scientific notation -> integer-valued -> int
        ("10.", 10),       # bare trailing dot -> integer-valued -> int
        (".5", 0.5),       # bare leading dot -> non-integer -> float
        ("１２３", 123),     # full-width digits accepted by int()
    )
    for text_id, number in cases:
        assert _canonical_id(text_id) == number, text_id
        inp = AnnotationInput(
            annotations=[{"id": text_id, "compound_name": "MZ", "score": 0.5}],
            feature_table=[],
            library=[{"#Scan#": number, "Compound_Name": "GN", "MQScore": 0.9}],
        )
        rows = AnnotationProcessor().process(inp).annotations
        assert len(rows) == 1, text_id        # collapsed onto one feature
        assert rows[0]["Feature ID"] == number, text_id
        assert rows[0]["Compound MZmine"] == "MZ", text_id   # text-id ann matched
        assert rows[0]["Compound GNPS"] == "GN", text_id     # numeric-id lib matched


def test_nan_string_id_is_dropped_like_a_blank_in_any_case():
    # A literal "nan" id parses to NaN, which is a blank marker, not a scan id, so
    # it is dropped exactly like None / float('nan') / an empty cell — in any case
    # spelling ("nan", "NaN", "NAN"). (test_blank_id_is_dropped_not_crashed already
    # covers lowercase "nan"; this pins the case-insensitivity and the decision.)
    for blank in ("nan", "NaN", "NAN"):
        assert _canonical_id(blank) is _MISSING_ID, blank
        inp = AnnotationInput(
            annotations=[
                {"id": blank, "compound_name": "ghost", "score": 0.5},
                {"id": 1, "compound_name": "real", "score": 0.5},
            ],
            feature_table=[],
            library=[],
        )
        ids = [r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations]
        assert ids == [1], blank  # the "nan" row dropped, not emitted as a feature


def test_infinity_string_id_is_kept_as_a_text_id_not_dropped():
    # Unlike "nan", an "inf"/"-inf"/"Infinity" id parses to infinity — also not a
    # usable number, but it is kept verbatim as a *text* id rather than dropped. So
    # it is a real (string-keyed) feature and never collides with a numeric id.
    for inf_id in ("inf", "-inf", "Infinity", "-Infinity"):
        assert _canonical_id(inf_id) == inf_id, inf_id
    inp = AnnotationInput(
        annotations=[
            {"id": "inf", "compound_name": "inf-row", "score": 0.5},
            {"id": 5, "compound_name": "five", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    by_id = {r["Feature ID"]: r for r in AnnotationProcessor().process(inp).annotations}
    assert set(by_id) == {"inf", 5}                   # distinct features, no collapse
    assert by_id["inf"]["Compound MZmine"] == "inf-row"
    assert isinstance(by_id["inf"]["Feature ID"], str)  # kept as text, not a number


def test_blank_string_id_is_dropped_not_a_feature():
    # A plain csv.DictReader yields "" (not NaN) for an empty id cell, and a
    # padded blank yields whitespace. Neither is a usable id: both must be
    # dropped like None/NaN, not emitted as a bogus empty/whitespace feature.
    assert _canonical_id("") is _MISSING_ID
    assert _canonical_id("   ") is _MISSING_ID
    inp = AnnotationInput(
        annotations=[
            {"id": "", "compound_name": "blank", "score": 0.5},
            {"id": "   ", "compound_name": "spaces", "score": 0.5},
            {"id": 1, "compound_name": "real", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    ids = [r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations]
    assert ids == [1]


def test_pandas_na_id_is_dropped_not_a_feature():
    # pandas' nullable dtypes (and the pandas>=3 default string dtype) represent a
    # blank cell as pd.NA / pd.NaT, not float('nan') — and an object-dtype column
    # carries pd.NA intact through to_dict("records"), which is exactly the
    # "database result set" / convert_dtypes() path the README invites. pd.NA is
    # not None, so a bare `value is None` check would miss it and leak a bogus
    # "<NA>" feature (and collapse every blank-id row into it). Both NA scalars
    # must canonicalise to the missing sentinel and drop, like None/NaN.
    assert _canonical_id(pd.NA) is _MISSING_ID
    assert _canonical_id(pd.NaT) is _MISSING_ID
    inp = AnnotationInput(
        annotations=[
            {"id": pd.NA, "compound_name": "ghost", "score": 0.5},
            {"id": pd.NaT, "compound_name": "ghost2", "score": 0.9},
            {"id": 1, "compound_name": "real", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    ids = [r["Feature ID"] for r in AnnotationProcessor().process(inp).annotations]
    assert ids == [1]  # both NA rows dropped, not merged into one "<NA>" feature


@pytest.mark.parametrize(
    "true_id, false_id",
    [
        (True, False),            # Python bool
        (np.True_, np.bool_(False)),  # numpy bool
    ],
    ids=["python-bool", "numpy-bool"],
)
def test_boolean_ids_are_kept_as_text_not_integer_ids(true_id, false_id):
    # bool is an int subclass, so without the explicit guard True/False would
    # canonicalise to the integer ids 1/0. They must stay text in both the
    # canonical key and the sort, so a boolean id can't collide with feature 0/1.
    #
    # Both flavors are checked: a *numpy* bool (what pandas hands back for a bool
    # cell) is NOT a Python ``bool`` instance but does expose ``__index__``, so
    # without matching it explicitly it would slip past the bool check into the int
    # path and collapse onto 1/0 — this guards that numpy and Python bools behave
    # identically.
    assert _canonical_id(true_id) == "True"
    assert _canonical_id(false_id) == "False"
    assert _sort_key(true_id) == (1, "True", None)
    # End-to-end: a boolean id and the integer id 1 are distinct features and
    # sorting the mixed set does not raise.
    inp = AnnotationInput(
        annotations=[
            {"id": 1, "compound_name": "int-one", "score": 0.5},
            {"id": true_id, "compound_name": "bool-true", "score": 0.5},
        ],
        feature_table=[],
        library=[],
    )
    by_id = {r["Feature ID"]: r for r in AnnotationProcessor().process(inp).annotations}
    assert by_id[1]["Compound MZmine"] == "int-one"
    assert by_id["True"]["Compound MZmine"] == "bool-true"


def test_boolean_id_and_literal_true_string_id_merge():
    # The flip side of keeping bools as text: a boolean id True and the *literal*
    # string id "True" both canonicalise to "True", so they collapse into one
    # feature (the higher-scoring row winning, like any cross-type merge). This
    # can't arise from real scan ids but is pinned as a documented decision (see
    # _canonical_id) so it isn't "fixed" by accident.
    assert _canonical_id(True) == _canonical_id("True") == "True"
    inp = AnnotationInput(
        annotations=[
            {"id": True, "compound_name": "bool-row", "score": 0.1},
            {"id": "True", "compound_name": "str-row", "score": 0.9},
        ],
        feature_table=[],
        library=[],
    )
    rows = AnnotationProcessor().process(inp).annotations
    assert len(rows) == 1  # collapsed into one feature, not two
    assert rows[0]["Feature ID"] == "True"
    assert rows[0]["Compound MZmine"] == "str-row"  # the higher score won


def test_canonical_id_handles_numpy_integer_scalar():
    # pandas hands back numpy scalars, not Python ints. A numpy integer isn't an
    # ``int`` instance but exposes ``__index__``, so it must still canonicalise to
    # an exact Python int (and merge with the same id supplied as a plain int).
    assert _canonical_id(np.int64(5)) == 5
    assert isinstance(_canonical_id(np.int64(5)), int)


def test_canonical_id_numpy_float_infinity_is_kept_as_text():
    # A numpy (non-str, non-int) ±inf reaches the numeric-ish fallback path and,
    # like a string "inf", must be kept as text rather than treated as a usable
    # feature id.
    assert _canonical_id(np.float64("inf")) == "inf"
    assert _canonical_id(np.float64("-inf")) == "-inf"


def test_canonical_id_unconvertible_value_falls_back_to_text():
    # A value that is none of None/bool/int/__index__/str and can't be coerced to
    # float (e.g. a tuple) must not crash: it falls back to its string form.
    assert _canonical_id((1, 2)) == "(1, 2)"


def test_canonical_id_survives_values_whose_na_check_raises():
    # The missing-id guard runs pd.isna; on an array-like (here a list) that
    # returns an array whose truthiness raises. _isna_scalar must swallow
    # that and report "not missing" rather than propagate the error — so such a
    # value is not dropped but falls through to its string form. (A tuple takes
    # the scalar pd.isna path; a list is what forces the array branch.)
    assert _canonical_id([1, 2]) == "[1, 2]"


def test_canonical_id_numpy_nan_is_missing():
    # A numpy NaN (what a blank numeric cell becomes) canonicalises to the missing
    # sentinel, like Python float('nan'), so the row is dropped not merged.
    assert _canonical_id(np.float64("nan")) is _MISSING_ID
