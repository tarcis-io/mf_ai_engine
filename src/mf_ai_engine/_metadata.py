"""Package identity, read once from the installed distribution metadata.

The single source of truth for these values is ``pyproject.toml``. The build backend
writes them into the installed distribution's metadata, and this module reads them back
through :mod:`importlib.metadata` — so a consumer gets them from the installed package,
never by parsing ``pyproject.toml`` at run time. A source tree that was never installed
has no metadata, so each field falls back to a neutral default.

``display_name`` is the one exception: Python package metadata has no "display name"
field, so the human-facing name lives here as the package's single source for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from email.utils import parseaddr
from importlib.metadata import PackageNotFoundError
from importlib.metadata import metadata as _dist_metadata

# Distribution (``project.name``) to read, the human-facing name (no metadata field
# carries it), and the version reported when the package metadata is unavailable.
_DISTRIBUTION = "mf_ai_engine"
_DISPLAY_NAME = "MassFlow AI Engine"
_FALLBACK_VERSION = "0.0.0"


@dataclass(frozen=True, slots=True)
class Metadata:
    """The package's identity, as read from the installed distribution metadata.

    Every field but ``display_name`` is declared in ``pyproject.toml`` and surfaced via
    :mod:`importlib.metadata`; see the module docstring.
    """

    name: str
    display_name: str
    version: str
    description: str
    author: str
    author_email: str
    repository: str
    keywords: tuple[str, ...]


def _repository(project_urls: list[str]) -> str:
    """The ``Repository`` URL from the metadata's ``Project-URL`` entries, or "".

    Each entry is ``"<label>, <url>"`` (from ``[project.urls]``); the one labelled
    ``Repository`` (case-insensitively) wins, else an empty string.
    """
    for entry in project_urls:
        label, _, url = entry.partition(",")
        if label.strip().lower() == "repository":
            return url.strip()
    return ""


def _read_metadata() -> Metadata:
    """Build :class:`Metadata` from the installed distribution, or fall back.

    A source tree with no installed metadata yields neutral defaults (version
    ``"0.0.0"``, empty strings / tuple), with ``display_name`` still set.
    """
    try:
        meta = _dist_metadata(_DISTRIBUTION)
    except PackageNotFoundError:
        return Metadata(
            name=_DISTRIBUTION,
            display_name=_DISPLAY_NAME,
            version=_FALLBACK_VERSION,
            description="",
            author="",
            author_email="",
            repository="",
            keywords=(),
        )
    # First (and only) author's name and email. ``authors = [{name, email}]`` is
    # written as ``Author-email: "Name <email>"``; parse both from there, falling back
    # to the plain ``Author`` field for the name when it is present.
    realname, author_email = parseaddr(meta.get("Author-email", ""))
    author = meta.get("Author", "") or realname
    keywords = meta.get("Keywords", "")
    return Metadata(
        name=meta.get("Name", _DISTRIBUTION),
        display_name=_DISPLAY_NAME,
        version=meta.get("Version", _FALLBACK_VERSION),
        description=meta.get("Summary", ""),
        author=author,
        author_email=author_email,
        repository=_repository(meta.get_all("Project-URL") or []),
        keywords=tuple(k.strip() for k in keywords.split(",") if k.strip()),
    )


# Read once at import; a consumer reads these attributes rather than the metadata API
# (or ``pyproject.toml``) directly.
metadata = _read_metadata()
