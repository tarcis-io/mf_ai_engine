"""AnnotationProcessor — build a per-feature annotation table from MZmine + GNPS data.

This processor merges three input tables (annotations, the GNPS feature
table, and the GNPS library matches) into a single *annotations* table: one
record per feature annotated by either source, carrying the feature's measured
values alongside each source's identity, structure, library-match, and taxonomy
fields. :data:`ANNOTATION_COLUMNS` (built from the field maps below) is the exact,
ordered output schema.

Every output field is a **direct passthrough** of an input column — nothing is
interpreted, scored against a threshold, picked between sources, or otherwise
derived. Any downstream decisions (choosing a best-of name, confidence levels,
compound-class flags, group comparisons, summaries, ...) are left to the caller.

Unlike a file-based pipeline, this processor is **I/O-free**: it accepts and
returns plain Python records (``list[dict]``), one dict per row. That maps
directly onto loaded CSV rows, database result sets, JSON arrays, or
``DataFrame.to_dict("records")``. pandas is used internally for the merge, but
never appears at the boundary.

Feature matching
----------------
Features are joined across the three tables by the **value** of their shared
feature id (``id`` / ``row ID`` / ``#Scan#`` — the first recognised column in
each table), canonicalised so the same feature matches even when sources disagree
on type (``1``, ``1.0`` and ``"1"`` are one feature).
:func:`~mf_ai_engine.processors._ids._canonical_id` is the exact specification of that
normalisation and its edge cases (numeric-looking strings, blanks, booleans,
large-integer precision).

A feature annotated by only one source is still emitted, with the other source's
columns left blank — the output row set is the **union of features annotated by
either source**. A feature present only in the feature table (annotated by neither
MZmine nor GNPS) is omitted.

The processor tolerates the mess real tables carry: a blank id drops its row (not
merged with every other blank), the per-source "best match" is the highest
numeric ``score`` / ``MQScore`` with a deterministic first-in-order tie-break, and
an empty table or missing mapped column contributes blanks rather than raising.

See the README for a usage example and the loading-from-CSV pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from mf_ai_engine.processors._ids import (
    _ANNOTATION_ID_CANDIDATES,
    _FEATURE_TABLE_ID_CANDIDATES,
    _LIBRARY_ID_CANDIDATES,
    _sort_key,
    _unique_by_canonical_id,
)
from mf_ai_engine.processors._records import (
    Records,
    _check_records,
    _emit_records,
    _FeatureIndexed,
    _first_present,
    _to_finite_numeric,
    _to_float_or_none,
    _to_text,
)
from mf_ai_engine.processors.base import Processor

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

# Output schema, single source of truth. Each field maps an output column to its
# source input column AND a render-kind tag: a numeric column renders as float|None,
# a text column as str|"". ANNOTATION_COLUMNS, the column order, the input-column
# projections, and _NUMERIC_COLUMNS all derive from these specs, so they can't drift.
_Kind = Literal["numeric", "text"]
_NUM: _Kind = "numeric"
_TXT: _Kind = "text"


_FEATURE_TABLE_SPEC: dict[str, tuple[str, _Kind]] = {
    # MZmine feature-level columns are passed through when the supplied feature table
    # carries them (an absent column -> blank, not an error; see AnnotationInput).
    # Existing columns keep their original order; new full-export families are grouped
    # beside their kin. Each field tags its render kind inline; the id / group /
    # network / ion-identity *labels* stay text even when numeric-looking.
    # Intrinsic feature properties (reformatted GNPS spellings).
    "m/z": ("row m/z", _NUM),
    "RT (min)": ("row retention time", _NUM),
    "Neutral Mass": ("neutral M mass", _NUM),
    "Best Ion": ("best ion", _TXT),
    "Ion Mobility": ("ion_mobility", _NUM),
    "Ion Mobility Unit": ("ion_mobility_unit", _TXT),
    "CCS": ("ccs", _NUM),
    "Intensity Measure": ("intensity_measure", _TXT),
    "Auto MS2 Verify": ("auto MS2 verify", _TXT),
    # Feature coordinate / intensity aggregates and their ranges (full MZmine export,
    # which spells m/z and RT 'mz' / 'rt' rather than 'row m/z' / 'row retention time').
    "Feature m/z": ("mz", _NUM),
    "Feature RT (min)": ("rt", _NUM),
    "Feature Area": ("area", _NUM),
    "Feature Height": ("height", _NUM),
    "Intensity Range Min": ("intensity_range:min", _NUM),
    "Intensity Range Max": ("intensity_range:max", _NUM),
    "m/z Range Min": ("mz_range:min", _NUM),
    "m/z Range Max": ("mz_range:max", _NUM),
    "RT Range Min": ("rt_range:min", _NUM),
    "RT Range Max": ("rt_range:max", _NUM),
    # QC reproducibility (RSD across samples, full MZmine export).
    "Area RSD": ("sample_rsd:area_rsd", _NUM),
    "Height RSD": ("sample_rsd:height_rsd", _NUM),
    # Ion-identity-network block: the reformatted GNPS IIN fields, then charge / MS2.
    "Correlation Group ID": ("correlation group ID", _TXT),
    "Annotation Network Number": ("annotation network number", _TXT),
    "Partners": ("partners", _TXT),
    "Identified By N": ("identified by n=", _NUM),
    "Charge": ("charge", _NUM),
    "MS2 Scans": ("fragment_scans", _NUM),
    # Alignment scores (full MZmine export).
    "Alignment Rate": ("alignment_scores:rate", _NUM),
    "Aligned Features N": ("alignment_scores:aligned_features_n", _NUM),
    "Extra Aligned Features": ("alignment_scores:align_extra_features", _NUM),
    "Alignment m/z Diff": ("alignment_scores:mz_diff", _NUM),
    "Alignment m/z Diff (ppm)": ("alignment_scores:mz_diff_ppm", _NUM),
    "Alignment RT Error": ("alignment_scores:rt_absolute_error", _NUM),
    "Alignment Ion Mobility Error": (
        "alignment_scores:ion_mobility_absolute_error",
        _NUM,
    ),
    "Alignment Weighted Distance": ("alignment_scores:weighted_distance_score", _NUM),
    # Feature group and molecular-networking block.
    "Feature Group": ("feature_group", _TXT),
    "Molecular Network Cluster": ("molecular_networking:net_cluster_id", _TXT),
    "Molecular Network Community": ("molecular_networking:net_community_id", _TXT),
    "Molecular Network Cluster Size": ("molecular_networking:net_cluster_size", _NUM),
    "Molecular Network Community Size": (
        "molecular_networking:net_community_size",
        _NUM,
    ),
    "Molecular Network Edges": ("molecular_networking:edges", _NUM),
    # Ion identities block.
    "Ion Identity": ("ion_identities:ion_identities", _TXT),
    "Ion Identity Neutral Mass": ("ion_identities:neutral_mass", _NUM),
    "Ion Identity IIN ID": ("ion_identities:iin_id", _TXT),
    "Ion Identity List Size": ("ion_identities:list_size", _NUM),
    "Ion Identity Partner Rows": ("ion_identities:partner_row_ids", _TXT),
    "Ion Identity Consensus Formulas": ("ion_identities:consensus_formulas", _TXT),
    "Ion Identity Simple Formulas": ("ion_identities:simple_formulas", _TXT),
    # MZmine spectral-library match block: the headline score, then the full match.
    "MZmine Match Score": ("spectral_db_matches:similarity_score", _NUM),
    "Spectral Match Name": ("spectral_db_matches:spectral_db_matches", _TXT),
    "Spectral Match Compound": ("spectral_db_matches:compound_name", _TXT),
    "Spectral Match Formula": ("spectral_db_matches:mol_formula", _TXT),
    "Spectral Match Adduct": ("spectral_db_matches:ion_adduct", _TXT),
    "Spectral Match SMILES": ("spectral_db_matches:smiles", _TXT),
    "Spectral Match Isomeric SMILES": ("spectral_db_matches:isomeric_smiles", _TXT),
    "Spectral Match InChI": ("spectral_db_matches:inchi", _TXT),
    "Spectral Match CAS": ("spectral_db_matches:cas", _TXT),
    "Spectral Match Entry": ("spectral_db_matches:entry_id", _TXT),
    "Spectral Match Database": ("spectral_db_matches:database_name", _TXT),
    "Spectral Match Precursor m/z": ("spectral_db_matches:precursor_mz", _NUM),
    "Spectral Match Neutral Mass": ("spectral_db_matches:neutral_mass", _NUM),
    "Spectral Match m/z Diff": ("spectral_db_matches:mz_diff", _NUM),
    "Spectral Match m/z Diff (ppm)": ("spectral_db_matches:mz_diff_ppm", _NUM),
    "Spectral Match RT Error": ("spectral_db_matches:rt_absolute_error", _NUM),
    "Spectral Match Matching Signals": ("spectral_db_matches:n_matching_signals", _NUM),
    "Spectral Match Explained Intensity": (
        "spectral_db_matches:explained_intensity_percent",
        _NUM,
    ),
    # MZmine preferred annotation (its chosen best-per-feature identification).
    "Preferred Annotation": ("preferred_annotation:preferred_annotation", _TXT),
    "Preferred Database": ("preferred_annotation:database_name", _TXT),
    "Preferred Compound": ("preferred_annotation:compound_name", _TXT),
    "Preferred Formula": ("preferred_annotation:mol_formula", _TXT),
    "Preferred Adduct": ("preferred_annotation:adduct", _TXT),
    "Preferred SMILES": ("preferred_annotation:smiles", _TXT),
    "Preferred Isomeric SMILES": ("preferred_annotation:isomeric_smiles", _TXT),
    "Preferred InChI": ("preferred_annotation:inchi", _TXT),
    "Preferred CAS": ("preferred_annotation:cas", _TXT),
    "Preferred Score": ("preferred_annotation:score", _NUM),
    "Preferred Precursor m/z": ("preferred_annotation:precursor_mz", _NUM),
    "Preferred Neutral Mass": ("preferred_annotation:neutral_mass", _NUM),
    "Preferred m/z Diff": ("preferred_annotation:mz_diff", _NUM),
    "Preferred m/z Diff (ppm)": ("preferred_annotation:mz_diff_ppm", _NUM),
    "Preferred RT Error": ("preferred_annotation:rt_absolute_error", _NUM),
    "Preferred Matching Signals": ("preferred_annotation:n_matching_signals", _NUM),
    "Preferred Explained Intensity": (
        "preferred_annotation:explained_intensity_percent",
        _NUM,
    ),
    "Preferred Annotation Method": ("preferred_annotation:annotation_method", _TXT),
    # Lipid annotations (MZmine lipid search).
    "Lipid Name": ("lipid_annotations:lipid_annotations", _TXT),
    "Lipid Quality Score": ("lipid_annotations:lipid_overall_quality_score", _NUM),
    "Lipid Formula": ("lipid_annotations:mol_formula", _TXT),
    "Lipid Adduct": ("lipid_annotations:ion_adduct", _TXT),
    "Lipid m/z Diff (ppm)": ("lipid_annotations:mz_diff_ppm", _NUM),
    "Lipid Explained Intensity": (
        "lipid_annotations:explained_intensity_percent",
        _NUM,
    ),
}
_ANNOTATION_SPEC: dict[str, tuple[str, _Kind]] = {
    # Score, precursor m/z, retention time, and ion mobility.
    "Score MZmine": ("score", _NUM),
    "Precursor m/z (MZmine)": ("precursor_mz", _NUM),
    "RT (MZmine)": ("rt", _NUM),
    "Ion Mobility (MZmine)": ("ion_mobility", _NUM),
    "CCS (MZmine)": ("ccs", _NUM),
    # Identity and structure.
    "Compound MZmine": ("compound_name", _TXT),
    "IUPAC Name MZmine": ("iupac_name", _TXT),
    "Adduct MZmine": ("adduct", _TXT),
    "Formula MZmine": ("mol_formula", _TXT),
    "SMILES MZmine": ("smiles", _TXT),
    "Isomeric SMILES MZmine": ("isomeric_smiles", _TXT),
    "InChI MZmine": ("inchi", _TXT),
    "InChIKey MZmine": ("inchi_key", _TXT),
    "CAS (MZmine)": ("cas", _TXT),
    # Library entry, match method, and spectrum locators (USIs).
    "Library Entry (MZmine)": ("entry_id", _TXT),
    "Internal ID (MZmine)": ("internal_id", _TXT),
    "Method (MZmine)": ("method", _TXT),
    "USI (MZmine)": ("usi", _TXT),
    "Query USI (MZmine)": ("query_spectrum_usi", _TXT),
}
_LIBRARY_SPEC: dict[str, tuple[str, _Kind]] = {
    # Every column the GNPS library match table (gnps_merged_results.tsv) carries is
    # passed through, grouped by concept; existing columns keep their original order,
    # new ones sit beside their kin. Each field tags its render kind inline.
    # Match score and number of library hits.
    "Score GNPS": ("MQScore", _NUM),
    "Number of Hits (GNPS)": ("NumberHits", _NUM),
    # Precursor / spectrum m/z, charge, and query-side coordinates.
    "Precursor m/z (GNPS)": ("Precursor_MZ", _NUM),
    "Exact Mass (GNPS)": ("ExactMass", _NUM),
    "Query m/z (GNPS)": ("SpecMZ", _NUM),
    "Library m/z (GNPS)": ("LibMZ", _NUM),
    "Charge (GNPS)": (
        "Charge",
        _TXT,
    ),  # text: mixes "1"/"-1" with signed "1+" across exports
    "Query Charge (GNPS)": ("SpecCharge", _NUM),
    "RT Query (GNPS)": ("RT_Query", _NUM),
    "TIC Query (GNPS)": ("TIC_Query", _NUM),
    # Identity and structure.
    "Compound GNPS": ("Compound_Name", _TXT),
    "Adduct GNPS": ("Adduct", _TXT),
    "Formula GNPS": ("molecular_formula", _TXT),
    "SMILES GNPS": ("Smiles", _TXT),
    "InChI GNPS": ("INCHI", _TXT),
    "InChI Aux (GNPS)": ("INCHI_AUX", _TXT),
    "InChIKey GNPS": ("InChIKey", _TXT),
    "InChIKey Planar (GNPS)": ("InChIKey-Planar", _TXT),
    "CAS (GNPS)": ("CAS_Number", _TXT),
    "PubMed ID (GNPS)": ("Pubmed_ID", _TXT),
    # Library entry, quality, and match error.
    "Library Name (GNPS)": ("LibraryName", _TXT),
    "Library Entry (GNPS)": ("SpectrumID", _TXT),
    "Library Scan (GNPS)": ("LibScan", _TXT),
    "Library USI (GNPS)": ("library_usi", _TXT),
    "Ion Mode (GNPS)": ("IonMode", _TXT),
    "Library Quality (GNPS)": ("LibraryQualityString", _TXT),
    "Library Class (GNPS)": ("Library_Class", _NUM),
    "MZ Error ppm (GNPS)": ("MZErrorPPM", _NUM),
    "Mass Error Da (GNPS)": ("MassDiff", _NUM),
    "Shared Peaks (GNPS)": ("SharedPeaks", _NUM),
    # Source and acquisition provenance.
    "Compound Source (GNPS)": ("Compound_Source", _TXT),
    "Organism (GNPS)": ("Organism", _TXT),
    "Ion Source (GNPS)": ("Ion_Source", _TXT),
    "Instrument (GNPS)": ("Instrument", _TXT),
    "PI (GNPS)": ("PI", _TXT),
    "Data Collector (GNPS)": ("Data_Collector", _TXT),
    "Spectrum File (GNPS)": ("SpectrumFile", _TXT),
    "File Scan Unique ID (GNPS)": ("FileScanUniqueID", _TXT),
    "Update Workflow Name (GNPS)": ("UpdateWorkflowName", _TXT),
    "Tags (GNPS)": ("tags", _TXT),
    # Chemical taxonomy (NPClassifier, then ClassyFire).
    "NPClassifier Pathway": ("npclassifier_pathway", _TXT),
    "NPClassifier Superclass": ("npclassifier_superclass", _TXT),
    "NPClassifier Class": ("npclassifier_class", _TXT),
    "Superclass (GNPS)": ("superclass", _TXT),
    "Class (GNPS)": ("class", _TXT),
    "Subclass (GNPS)": ("subclass", _TXT),
}


def _sources(spec: dict[str, tuple[str, _Kind]]) -> dict[str, str]:
    """The ``output column -> source column`` map from a tagged field spec."""
    return {out: src for out, (src, _kind) in spec.items()}


# Plain output->source maps used everywhere downstream (schema, input-column
# projections, the merge); derived from the specs so the kind tags live in exactly
# one place and feed only _NUMERIC_COLUMNS below.
_FEATURE_TABLE_FIELDS = _sources(_FEATURE_TABLE_SPEC)
_ANNOTATION_FIELDS = _sources(_ANNOTATION_SPEC)
_LIBRARY_FIELDS = _sources(_LIBRARY_SPEC)

# Public output schema: the exact keys, in order, of every AnnotationResult record
# (feature id, then each mapped field). A tuple, so a caller can't mutate the shared
# schema in place. Re-exported from mf_ai_engine.processors.
ANNOTATION_COLUMNS = (
    "Feature ID",
    *_FEATURE_TABLE_FIELDS,
    *_ANNOTATION_FIELDS,
    *_LIBRARY_FIELDS,
)

# Numeric output columns, DERIVED from the specs' kind tags (never hand-listed), so
# a mapped field can't exist without declaring how it renders and this set can't
# drift from the maps. frozenset so the shared schema can't be mutated in place.
_NUMERIC_COLUMNS = frozenset(
    out
    for spec in (_FEATURE_TABLE_SPEC, _ANNOTATION_SPEC, _LIBRARY_SPEC)
    for out, (_src, _kind) in spec.items()
    if _kind == _NUM
)

# The only *input* columns each table is ever read for: its id candidates plus
# the source columns its field map pulls. Derived from the lists above (never
# hand-maintained) so they can't drift. _records_to_frame projects to these, so
# a wide export (hundreds of unmapped columns) never materialises the columns the
# merge ignores. The id candidates come first so a table carrying several keeps
# all of them and id precedence is still decided by _first_present.
_ANNOTATION_INPUT_COLUMNS = [*_ANNOTATION_ID_CANDIDATES, *_ANNOTATION_FIELDS.values()]
_FEATURE_TABLE_INPUT_COLUMNS = [
    *_FEATURE_TABLE_ID_CANDIDATES,
    *_FEATURE_TABLE_FIELDS.values(),
]
_LIBRARY_INPUT_COLUMNS = [*_LIBRARY_ID_CANDIDATES, *_LIBRARY_FIELDS.values()]


# ---------------------------------------------------------------------------
# I/O containers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AnnotationInput:
    """The three input tables, each a list of records (one dict per row).

    Column names follow the MZmine / GNPS conventions — ``id`` / ``compound_name`` /
    ``score`` / ... for annotations, ``row ID`` / ``row m/z`` / ... for the feature
    table, ``#Scan#`` / ``Compound_Name`` / ``MQScore`` / ... for the library. Each is
    read only for the columns in the ``_*_FIELDS`` maps below; unmapped columns are
    ignored.

    ``feature_table`` accepts either MZmine export — the reformatted GNPS table or the
    full MZmine table — without configuration: the output passes through whichever
    mapped columns the supplied table carries, and columns it lacks come out blank. See
    the module docstring for the matching and passthrough rules.
    """

    annotations: Records = field(default_factory=list)
    feature_table: Records = field(default_factory=list)
    library: Records = field(default_factory=list)


@dataclass(slots=True)
class AnnotationResult(_FeatureIndexed):
    """Output of AnnotationProcessor: the per-feature annotation records.

    ``by_id`` (records keyed by ``Feature ID``) comes from :class:`_FeatureIndexed`.
    """

    annotations: Records = field(default_factory=list)

    @property
    def _feature_records(self) -> Records:
        return self.annotations


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _records_to_frame(records: Records, keep: list[str]) -> pd.DataFrame:
    """Build an ``object``-dtype DataFrame of just the columns the merge reads.

    ``keep`` is the table's id candidates plus its mapped source columns (one of
    the ``_*_INPUT_COLUMNS`` lists); only those that a record actually carries are
    kept, in ``keep`` order. Projecting here means a wide export (the full MZmine
    feature table is hundreds of columns) never materialises the columns the merge
    ignores — only the handful it reads. An empty ``records``, or one carrying none
    of ``keep``, yields a frame with no usable id column, which
    :func:`_index_by_feature` already handles.

    Object dtype keeps every cell as its original Python value, so
    :func:`_canonical_id` sees exact ids instead of a column pandas has already
    coerced to ``float64`` (which would round large integer ids through float at
    construction time). The numeric output paths coerce with ``pd.to_numeric``
    themselves and are unaffected.
    """
    if not records:
        return pd.DataFrame()
    present = set().union(*(record.keys() for record in records))
    columns = [col for col in keep if col in present]
    return pd.DataFrame(records, columns=columns, dtype=object)


def _index_by_feature(
    df: pd.DataFrame, id_candidates: list[str], score_col: str | None = None
) -> pd.DataFrame | None:
    """Index ``df`` by feature id, keeping the highest-``score_col`` row per id.

    The sort is stable, so when several rows for a feature share the same score
    the first one in input order is kept — making the result deterministic. With
    ``score_col=None`` (or a column the table lacks) no scoring is applied and
    the first row per id wins — the behaviour wanted for the unscored feature
    table. Returns ``None`` when the table has no recognisable id column (e.g.
    empty).
    """
    id_col = _first_present(df.columns, id_candidates)
    if id_col is None:
        return None
    if score_col is not None and score_col in df.columns:
        # Rank numerically, not lexically ("low" > "high"). Non-numeric, blank,
        # and non-finite (±inf) scores all coerce to NaN and sort last, so a real
        # finite winner always beats them (_to_finite_numeric does the coerce).
        score = _to_finite_numeric(df[score_col])
        # reset_index(drop=True) makes the sorted .index a positional .iloc
        # selector (df here always has a RangeIndex, so this is defensive).
        ordered = df.iloc[
            score.reset_index(drop=True)
            .sort_values(ascending=False, na_position="last", kind="stable")
            .index
        ]
    else:
        ordered = df
    # Deduplicate on the *canonical* id (not the raw one), keeping the first per
    # id — which the score sort above has made the best-scoring. Canonicalising
    # first is what lets 1 and "1" collapse into one feature.
    indexed = ordered.set_index(id_col)
    return _unique_by_canonical_id(indexed)


def _aligned_column(
    source: pd.DataFrame | None, feature_ids: pd.Index, src_col: str
) -> pd.Series:
    """Align ``source[src_col]`` to ``feature_ids`` (missing rows/table -> NA)."""
    if source is not None and src_col in source.columns:
        return source[src_col].reindex(feature_ids)
    return pd.Series(pd.NA, index=feature_ids)


def _column_values(out_col: str, aligned: pd.Series) -> list[Any]:
    """Render one aligned source column as its output cells, in row order.

    A numeric column (per :data:`_NUMERIC_COLUMNS`) becomes ``float`` | ``None`` —
    blank, non-numeric and non-finite (``±inf``) cells all become ``None``, finite
    cells plain Python floats (never a bool that happened to pass ``to_numeric``):
    :func:`_to_finite_numeric` masks non-finite to NaN, then :func:`_to_float_or_none`
    renders each scalar. Every other column becomes ``str`` via :func:`_to_text`
    (blank -> ``""``). This is the per-column value contract the output rests on.

    Deliberately per-cell in Python (not vectorised) for exact float/None/str control;
    on very large/wide tables this loop dominates, so vectorise here if profiling asks.
    """
    if out_col in _NUMERIC_COLUMNS:
        nums = _to_finite_numeric(aligned)
        return [_to_float_or_none(n) for n in nums]
    return [_to_text(v) for v in aligned]


def _build_records(
    annotations: pd.DataFrame,
    feature_table: pd.DataFrame,
    library: pd.DataFrame,
) -> Records:
    """Merge the three projected frames into the per-feature annotation records.

    The final assembly step behind :meth:`AnnotationProcessor.process`, kept a plain
    module function because it needs no processor state. Scored tables keep the
    highest-scoring row per feature; the unscored feature table keeps the first row
    per id; the emitted row set is the union of features annotated by either source.
    """
    ann = _index_by_feature(annotations, _ANNOTATION_ID_CANDIDATES, "score")
    lib = _index_by_feature(library, _LIBRARY_ID_CANDIDATES, "MQScore")
    feat = _index_by_feature(feature_table, _FEATURE_TABLE_ID_CANDIDATES)

    ids: set[Any] = set()
    if ann is not None:
        ids |= set(ann.index)
    if lib is not None:
        ids |= set(lib.index)
    if not ids:
        return []
    # ordered_ids is the source of truth for the emitted Feature ID values and their
    # exact types; the object-dtype index below only aligns the source columns and
    # never re-coerces them.
    ordered_ids = sorted(ids, key=_sort_key)
    feature_ids = pd.Index(ordered_ids, name="Feature ID", dtype=object)

    # Each output column is a positional list aligned to ordered_ids; ``columns``
    # preserves insertion order, i.e. the schema order (see _column_values for the
    # numeric -> float|None / text -> str rendering).
    columns: dict[str, list[Any]] = {}
    for source, mapping in (
        (feat, _FEATURE_TABLE_FIELDS),
        (ann, _ANNOTATION_FIELDS),
        (lib, _LIBRARY_FIELDS),
    ):
        for out_col, src_col in mapping.items():
            aligned = _aligned_column(source, feature_ids, src_col)
            columns[out_col] = _column_values(out_col, aligned)

    return _emit_records(ordered_ids, columns)


# ---------------------------------------------------------------------------
# The processor
# ---------------------------------------------------------------------------


class AnnotationProcessor(Processor[AnnotationInput, AnnotationResult]):
    """Merge MZmine + GNPS tables into a per-feature annotation table.

    Input and output are plain records (``list[dict]``) via :class:`AnnotationInput`
    and :class:`AnnotationResult`, so the processor is independent of any storage
    format (CSV, database, JSON, ...).
    """

    def process(self, data: AnnotationInput) -> AnnotationResult:
        """Build the annotations table from the three input tables."""
        _check_records(data.annotations, "annotations")
        _check_records(data.feature_table, "feature_table")
        _check_records(data.library, "library")

        annotations = _records_to_frame(data.annotations, _ANNOTATION_INPUT_COLUMNS)
        feature_table = _records_to_frame(
            data.feature_table, _FEATURE_TABLE_INPUT_COLUMNS
        )
        library = _records_to_frame(data.library, _LIBRARY_INPUT_COLUMNS)

        records = _build_records(annotations, feature_table, library)
        return AnnotationResult(annotations=records)
