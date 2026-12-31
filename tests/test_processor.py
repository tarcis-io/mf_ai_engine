"""Tests for the Processor abstract base class and package surface."""

from __future__ import annotations

import pytest

import mf_ai_engine
from mf_ai_engine import Processor


def test_package_exposes_version():
    # A string version is always available (from metadata, or the source-tree
    # fallback), so callers can rely on mf_ai_engine.__version__.
    assert isinstance(mf_ai_engine.__version__, str)
    assert mf_ai_engine.__version__


def test_processor_is_abstract():
    # The ABC cannot be instantiated directly.
    with pytest.raises(TypeError):
        Processor()  # type: ignore[abstract]


def test_subclass_must_implement_process():
    class Incomplete(Processor):
        pass

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]


def test_concrete_subclass_works():
    class Upper(Processor):
        def process(self, data: str) -> str:
            return data.upper()

    proc = Upper()
    assert proc.process("hello") == "HELLO"


def test_parametrized_subclass_binds_its_io_types():
    # Processor is generic in its input/output types; a subclass may bind them
    # (Processor[int, str]) for a precise, checkable signature. At run time the
    # parameters are erased, so this just confirms binding doesn't break
    # instantiation or dispatch — the type precision itself is a static concern.
    class Stringify(Processor[int, str]):
        def process(self, data: int) -> str:
            return str(data)

    proc = Stringify()
    assert proc.process(42) == "42"
    assert proc.name == "Stringify"
    assert isinstance(proc, Processor)


def test_default_name_is_class_name():
    class Foo(Processor):
        def process(self, data=None):  # pragma: no cover - trivial
            return None

    assert Foo().name == "Foo"
    assert Foo(name="custom").name == "custom"


def test_empty_or_whitespace_name_falls_back_to_class_name():
    # Any falsy name (None, "", or whitespace) falls back to the class name, so
    # name is always a non-empty, useful label. Pin this so the `name or ...`
    # fallback isn't "tightened" into honoring an empty string by accident.
    class Baz(Processor):
        def process(self, data=None):  # pragma: no cover - trivial
            return None

    assert Baz(name="").name == "Baz"
    assert Baz(name="   ").name == "   "  # whitespace is truthy -> kept as given


def test_non_string_name_is_coerced_to_str():
    # The name annotation is str | None, so a truthy *non-str* name (e.g. a caller
    # passing an int) is coerced with str() rather than stored as-is — .name is
    # always a usable string for repr / logging. A falsy value (0) still falls back
    # to the class name, like "" / None.
    class Qux(Processor):
        def process(self, data=None):  # pragma: no cover - trivial
            return None

    named = Qux(name=123)  # type: ignore[arg-type]
    assert named.name == "123"
    assert isinstance(named.name, str)
    assert Qux(name=0).name == "Qux"  # type: ignore[arg-type]


def test_repr():
    class Bar(Processor):
        def process(self, data=None):  # pragma: no cover - trivial
            return None

    assert repr(Bar(name="x")) == "Bar(name='x')"


def test_top_level_package_surface_is_exactly_the_public_names():
    # Pin the top-level public surface: __all__ itself, and that every name it
    # promises is importable from mf_ai_engine. The subpackage surface is pinned
    # separately (the two tests below); this guards the top-level re-exports — e.g.
    # that the __version__ simplification didn't drop or rename a public name.
    assert set(mf_ai_engine.__all__) == {
        "Metadata",
        "Processor",
        "__version__",
        "metadata",
    }
    for name in mf_ai_engine.__all__:
        assert hasattr(mf_ai_engine, name), name


def test_processors_exposes_annotation_symbols():
    # The processors subpackage re-exports the annotation symbols for convenient
    # import.
    from mf_ai_engine import processors

    for name in (
        "AnnotationProcessor",
        "AnnotationInput",
        "AnnotationResult",
        "ANNOTATION_COLUMNS",
    ):
        assert getattr(processors, name) is not None


def test_processors_exposes_abundance_symbols():
    # The abundance processor, its I/O containers, and the Statistic / Measure config
    # types are all re-exported for convenient import.
    from mf_ai_engine import processors

    for name in (
        "AbundanceProcessor",
        "AbundanceInput",
        "AbundanceResult",
        "Statistic",
        "Measure",
    ):
        assert getattr(processors, name) is not None


def test_processors_unknown_attr_raises_attribute_error():
    # Accessing a name the subpackage doesn't define raises, as usual.
    from mf_ai_engine import processors

    with pytest.raises(AttributeError):
        # The missing attribute is the point of the test, so both mypy's
        # attr-defined and ruff's B018 (useless expression) are expected here.
        processors.NoSuchSymbol  # type: ignore[attr-defined]  # noqa: B018
