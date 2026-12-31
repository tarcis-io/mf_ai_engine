# mf_ai_engine

[![CI](https://github.com/tarcis-io/mf_ai_engine/actions/workflows/ci.yml/badge.svg)](https://github.com/tarcis-io/mf_ai_engine/actions/workflows/ci.yml)

The **MassFlow AI Engine** — a reusable, importable library of *processors* for
MZmine + GNPS metabolomics batches.

Processors are I/O-free: inputs and outputs are plain records (`list[dict]`), so they
work with loaded CSV rows, database result sets, or JSON — anything that round-trips
through `DataFrame.to_dict("records")`. **The module docstrings are the authoritative
spec** (the full column schema, id matching, aggregation, and the empty-vs-error
rules); this README is just a quickstart.

## Install

Requires **Python 3.12 or newer**.

```bash
pip install -e .           # runtime deps (pandas, numpy)
pip install -e ".[excel]"  # + openpyxl, for callers that read/write .xlsx via pandas
```

## Usage

### Processor

`Processor` is the abstract base: subclass it and implement `process`. It is generic
(PEP 695) in its input/output types, which a subclass may bind
(`Processor[str, str]`) for a checked signature or leave unbound for an `Any` contract.

```python
from mf_ai_engine import Processor


class UppercaseProcessor(Processor):
    def process(self, data: str) -> str:
        return data.upper()


UppercaseProcessor().process("hello")  # -> "HELLO"
```

### AnnotationProcessor

Merges the MZmine + GNPS tables into a per-feature **annotation table** — one record
per feature annotated by either source. The output schema (the exact ordered keys of
every record) is `mf_ai_engine.processors.ANNOTATION_COLUMNS`.

```python
import pandas as pd
from mf_ai_engine.processors.annotation import AnnotationProcessor, AnnotationInput

result = AnnotationProcessor().process(
    AnnotationInput(
        annotations=pd.read_csv("annotations.csv").to_dict("records"),
        feature_table=pd.read_csv("gnps_feature_table.csv").to_dict("records"),
        library=pd.read_csv("gnps_merged_results.tsv", sep="\t").to_dict("records"),
    )
)
result.annotations  # list[dict], one per annotated feature
result.by_id        # {feature_id: record}, keyed by "Feature ID"
```

### AbundanceProcessor

Collapses the feature table's per-sample columns into one value per **sample type**
for a chosen `measure`, using the `filename → sample type` map in `metadata.csv`. It
canonicalises feature ids with the *same* rule as `AnnotationProcessor`, so the two
results join one-to-one on `Feature ID`.

```python
import pandas as pd
from mf_ai_engine.processors.abundance import AbundanceProcessor, AbundanceInput

result = AbundanceProcessor().process(
    AbundanceInput(
        feature_table=pd.read_csv("gnps_feature_table.csv").to_dict("records"),
        metadata=pd.read_csv("metadata.csv").to_dict("records"),
        statistic="mean",                           # also sum/max/min/median/count (see Statistic)
        measure="area",                             # also height/mz/rt/... + detection_rate (see Measure)
        sample_type_field="ATTRIBUTE_Sample_Type",  # any ATTRIBUTE_* column
    )
)
result.abundances    # list[dict]: {"Feature ID": fid, "<sample type>": value, ...}
result.sample_types  # the ordered sample-type columns in every record
result.by_id         # {feature_id: record}
```

To group by several metadata fields at once, `candidate_fields(metadata)` lists the
groupable columns and `process_fields(data, fields)` returns `{field: AbundanceResult}`
(always a dict, even for one field; `fields=None` picks a sensible default):

```python
from mf_ai_engine.processors.abundance import (
    AbundanceProcessor, AbundanceInput, candidate_fields,
)

metadata = pd.read_csv("metadata.csv").to_dict("records")
data = AbundanceInput(
    feature_table=pd.read_csv("gnps_feature_table.csv").to_dict("records"),
    metadata=metadata,
)
results = AbundanceProcessor().process_fields(data, candidate_fields(metadata))
results["ATTRIBUTE_Specie"].abundances  # the per-species table
```

## Metadata

`mf_ai_engine.metadata` exposes the package's identity, read once from the installed
distribution — so callers get it through `importlib.metadata`, never by parsing
`pyproject.toml`:

```python
from mf_ai_engine import metadata

metadata.name          # "mf_ai_engine"
metadata.display_name  # "MassFlow AI Engine"
metadata.version       # "0.1.0"
metadata.description   # the one-line summary
metadata.author        # "Tarcisio Oliveira"
metadata.author_email  # "t@rcis.io"
metadata.repository    # the repository URL
metadata.keywords      # ("ai", "engine", "metabolomics", "gnps", "mzmine")
```

Every field except `display_name` is declared in `pyproject.toml` and surfaced via the
installed metadata (`display_name` has no metadata field, so it lives in the package).
`mf_ai_engine.__version__` remains available as the version on its own. A source tree
that was never installed has no metadata, so values fall back (version to `"0.0.0"`);
install the package to read the real ones.

## Development

```bash
pip install -e ".[dev]"
make check   # lint (ruff) + type-check (mypy) + tests under the 100% coverage gate
```

`make check` also runs in CI (GitHub Actions) on every push and pull request across
Python 3.12 through 3.15 — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml). The
workflow is a thin wrapper around `make check`, so a green local run is a green CI run.

## Layout

`src/` layout, so tests run against the installed package. `processors/base.py` holds
the `Processor` ABC, `processors/annotation.py` and `processors/abundance.py` the two
processors, and `processors/_ids.py` + `processors/_records.py` the primitives they
share (feature-id canonicalisation and the record helpers) — so neither processor
depends on the other's internals.

Each `tests/fixtures/batch_N/` is one real MZmine + GNPS export set; the integration
suites run every check against every batch via a `DATASETS` registry, so adding a batch
is a new directory plus a registry entry.
