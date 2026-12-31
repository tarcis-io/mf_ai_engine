"""Tests for the package metadata accessor in ``mf_ai_engine._metadata``."""

from __future__ import annotations

from email.message import Message
from importlib.metadata import PackageNotFoundError

import mf_ai_engine
from mf_ai_engine._metadata import Metadata, _read_metadata


def _fake_dist(**headers) -> Message:
    # A stand-in for importlib.metadata's PackageMetadata: email.message.Message
    # supports .get / .get_all and repeated Project-URL headers, like real metadata.
    msg = Message()
    for key, value in headers.items():
        name = key.replace("_", "-")
        for item in value if isinstance(value, list) else [value]:
            msg[name] = item
    return msg


def test_metadata_is_exposed_and_read_from_the_installed_distribution():
    # The package exposes a Metadata bundle sourced from the installed distribution, so
    # a consumer reads identity through importlib.metadata (via this accessor), never
    # pyproject.toml at run time. Values are pinned against pyproject.toml's [project].
    m = mf_ai_engine.metadata
    assert isinstance(m, Metadata)
    assert mf_ai_engine.Metadata is Metadata  # re-exported at the top level
    assert m.name.replace("-", "_") == "mf_ai_engine"
    assert m.display_name == "MassFlow AI Engine"
    assert m.version == mf_ai_engine.__version__
    assert m.author == "Tarcisio Oliveira"
    assert m.author_email == "t@rcis.io"
    assert m.repository == "https://github.com/tarcis-io/mf_ai_engine"
    assert "metabolomics" in m.keywords
    assert m.description  # the Summary, non-empty when installed


def test_read_metadata_extracts_fields_from_a_fake_distribution(monkeypatch):
    # Pin field extraction against a controlled metadata object (independent of what
    # the build backend emits): the Author field, the Repository Project-URL, and the
    # keyword split dropping surrounding spaces and blanks.
    fake = _fake_dist(
        Name="mf_ai_engine",
        Version="1.2.3",
        Summary="a summary",
        Author="Explicit Author",
        Keywords="a, b , ,c",
        Project_URL=[
            "Homepage, https://h",
            "Repository, https://repo",
            "Issues, https://i",
        ],
    )
    monkeypatch.setattr("mf_ai_engine._metadata._dist_metadata", lambda _name: fake)
    m = _read_metadata()
    assert m.name == "mf_ai_engine"
    assert m.version == "1.2.3"
    assert m.description == "a summary"
    assert m.author == "Explicit Author"
    assert m.author_email == ""  # no Author-email in this fake
    assert m.repository == "https://repo"
    assert m.keywords == ("a", "b", "c")
    assert m.display_name == "MassFlow AI Engine"


def test_read_metadata_author_from_email_and_missing_repository(monkeypatch):
    # No Author field -> the name is parsed from Author-email ("Name <email>"); no
    # Project-URL header at all -> repository "" (the lookup's fall-through).
    fake = _fake_dist(
        Name="mf_ai_engine",
        Version="0.1.0",
        Summary="s",
        Author_email="Jane Doe <jane@example.com>",
        Keywords="x",
    )
    monkeypatch.setattr("mf_ai_engine._metadata._dist_metadata", lambda _name: fake)
    m = _read_metadata()
    assert m.author == "Jane Doe"
    assert m.author_email == "jane@example.com"
    assert m.repository == ""
    assert m.keywords == ("x",)


def test_read_metadata_falls_back_when_not_installed(monkeypatch):
    # A source tree with no installed metadata -> neutral fallbacks, display_name set.
    def _raise(_name):
        raise PackageNotFoundError

    monkeypatch.setattr("mf_ai_engine._metadata._dist_metadata", _raise)
    assert _read_metadata() == Metadata(
        name="mf_ai_engine",
        display_name="MassFlow AI Engine",
        version="0.0.0",
        description="",
        author="",
        author_email="",
        repository="",
        keywords=(),
    )
