"""The :class:`Processor` base class and the concrete processors built on it,
each in its own module here and re-exported below for convenient import.
"""

from __future__ import annotations

from mf_ai_engine.processors.abundance import (
    AbundanceInput,
    AbundanceProcessor,
    AbundanceResult,
    Measure,
    Statistic,
    candidate_fields,
)
from mf_ai_engine.processors.annotation import (
    ANNOTATION_COLUMNS,
    AnnotationInput,
    AnnotationProcessor,
    AnnotationResult,
)
from mf_ai_engine.processors.base import Processor

# ANNOTATION_COLUMNS is the public output schema — the ordered tuple of columns in
# every AnnotationResult record — exposed so callers can build headers / validate.
# Statistic / Measure are the Literal types of AbundanceInput's two config fields,
# re-exported so a typed caller can annotate those arguments without reaching into
# the abundance module. candidate_fields lists a metadata's groupable columns, for
# callers that offer the sample_type_field choice (see process_fields).
__all__ = [
    "Processor",
    "AnnotationProcessor",
    "AnnotationInput",
    "AnnotationResult",
    "ANNOTATION_COLUMNS",
    "AbundanceProcessor",
    "AbundanceInput",
    "AbundanceResult",
    "candidate_fields",
    "Statistic",
    "Measure",
]
