# `rents` — Rent's Rule Parameters from DEF Files

A lightweight Python module and CLI that extracts **Rent's rule** parameters
($p$ and $t$, where $T = t \cdot G^p$) directly from CircuitNet DEF files
(`.def`, `.def.gz`, `.def.tgz`, `.tar.gz`, `.tar`) **without needing any LEF file**.

## Why no LEF is needed

Rent's rule relates the number of external signal terminals $T$ of a circuit
partition to the number of logic cells $G$ inside it:

$$T = t \cdot G^p$$

Everything required to build the cell-level hypergraph and compute $p$ and $t$
is already present in the DEF file:

- `COMPONENTS` provides every instance and its `(x, y)` placement origin.
- `NETS` provides the signal-net connectivity between components and primary
  `PIN`s. Unconnected physical-only instances (fillers, taps, decaps) are
  dropped automatically because they appear on no signal net, and
  `SPECIALNETS` (VDD/VSS power rails) are ignored.

## Existing Python libraries used

| Role | Library | Source | Why chosen |
|---|---|---|---|
| DEF parsing | [`spef-extractor`](https://pypi.org/project/spef-extractor/) (`spef_extractor.lef_def_parser.DefParser`) | [trimcao/lef-parser](https://github.com/trimcao/lef-parser) (MIT) | Pure Python, on PyPI, works on macOS (arm64/x86_64), Linux and Windows (unlike `lefdef`, which lacks macOS shared libraries, or `rawast`, which requires C++17 + CMake compilation). |
| Min-cut hypergraph partitioning (optional) | [`mtkahypar`](https://pypi.org/project/mtkahypar/) | [Mt-KaHyPar](https://github.com/kahypar/mt-kahypar) (MIT) | Pre-built wheels for macOS arm64 and Linux x86_64 across Python 3.10–3.14; true hypergraph cut objective. |
| Numerics & fitting | `numpy` | Already in FedCircuitNet `requirements.txt` | Vectorized recursive bisection, terminal counting, and log-log least-squares fit. |

Because `DefParser` expects an uncompressed path on disk and fails on some
detailed-routing syntax (e.g. `TAPER`), `rents/def_reader.py` transparently
streams `.def` / `.def.gz` / `.def.tgz` (whether a gzipped DEF or a tar
archive containing one or many DEFs) and pre-filters to the header,
`COMPONENTS`, and `NETS` connection lists before handing it to `DefParser`.

## Installation

Inside the FedCircuitNet environment (Python 3.11+):

```bash
pip install -r rents/requirements.txt
```

If you only need the default `placement` method, `mtkahypar` can be omitted:

```bash
pip install spef-extractor numpy
```

## Usage

### Command line

```bash
# Single DEF (.def, .def.gz, or .def.tgz)
python -m rents path/to/1-RISCY-a-1-c2-u0.7-m1-p1-f0.def.tgz

# Directory (or tar archive) of DEFs in parallel, writing a CSV
python -m rents path/to/defs/ --workers 4 --csv rents_N28.csv

# Intrinsic (placement-independent) Rent parameters via Mt-KaHyPar min-cut
python -m rents path/to/1-RISCY-a-1-c2-u0.7-m1-p1-f0.def.tgz --method mincut

# Inspect the per-level (mean G, mean T, in_fit) table
python -m rents path/to/1-RISCY-a-1-c2-u0.7-m1-p1-f0.def.tgz --levels
```

### Python module

```python
from rents import compute_rent_parameters, read_def, read_defs

# One-liner from a DEF path (.def, .def.gz, or single-DEF .def.tgz)
res = compute_rent_parameters("1-RISCY-a-1-c2-u0.7-m1-p1-f0.def.tgz")
print(res.p, res.t, res.r2)   # Rent exponent p, coefficient t, log-log R^2
print(res.as_dict())

# Or iterate over a multi-DEF tarball (.tgz / .tar.gz)
for netlist in read_defs("batch_01.tar.gz"):
    res = compute_rent_parameters(netlist, method="placement")
    print(res.name, res.p, res.t)
```

### Merging into FedCircuitNet metadata CSVs

The CSV produced by `--csv` uses the same `filename` key as `files/train_N28.csv`
and `files/test_N28.csv`:

```python
import pandas as pd

meta = pd.read_csv("files/train_N28.csv")
rent = pd.read_csv("rents_N28.csv").drop(columns=["error"])
extended = meta.merge(rent, on="filename", how="left")
```

## Methods

Both methods recursively bisect the netlist into $2, 4, 8, \dots$ blocks,
compute the per-level averages $(\bar{G}, \bar{T})$, and fit
$\log \bar{T} = \log t + p \log \bar{G}$ over **Region I** (default:
`min_block_cells=4` up to `max_block_fraction=1/64`, excluding the top I/O-saturated
Region II levels):

- `placement` *(default)*: median cut across the longer side of each block's
  placed bounding box (ties broken along the orthogonal axis). Deterministic,
  ~1 s per CircuitNet DEF. Measures the locality of the **actual physical
  placement**, so it varies across physical-design variations of the same RTL
  and acts as an upper bound on the intrinsic exponent.
- `mincut`: min-cut hypergraph bisection via `mtkahypar`. ~10–20 s per
  CircuitNet DEF. Measures the **intrinsic Rent exponent** of the netlist,
  independent of placement coordinates.

### Reference values on official CircuitNet-N28 sample DEFs

| Sample | Cells | Nets | `placement` ($p$, $t$, $R^2$) | `mincut` ($p$, $t$, $R^2$) |
|---|---:|---:|---|---|
| `1-RISCY-a-1-c2-u0.7-m1-p1-f0` | 53,516 | 54,632 | `p=0.6919, t=5.256, R^2=0.9997` | `p=0.5961, t=4.248, R^2=0.9983` |
| `2012-RISCY-b-1-c2-u0.7-m1-p1-f0` | 34,101 | 36,417 | `p=0.7503, t=4.625, R^2=0.9997` | `p=0.6332, t=4.123, R^2=0.9984` |
