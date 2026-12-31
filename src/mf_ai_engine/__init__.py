"""mf_ai_engine

MassFlow AI Engine - a reusable, importable library of processors for MZmine + GNPS
metabolomics batches.

The public surface is intentionally small:

    from mf_ai_engine import Processor

Concrete processors subclass :class:`Processor` and implement ``process``.
"""

from __future__ import annotations

# ``metadata`` is the package identity (name, version, author, ...) read once from the
# installed distribution; see mf_ai_engine._metadata. ``__version__`` is just its
# ``version`` field exposed on its own, for the conventional ``package.__version__``
# access — so the version has a single source (``_metadata`` already falls back to
# "0.0.0" for a source tree that was never installed). Only the base Processor is
# re-exported here — concrete processors live in their own modules, e.g.
# ``from mf_ai_engine.processors.annotation import AnnotationProcessor``.
from mf_ai_engine._metadata import Metadata, metadata
from mf_ai_engine.processors.base import Processor

__version__ = metadata.version

__all__ = ["Metadata", "Processor", "__version__", "metadata"]
