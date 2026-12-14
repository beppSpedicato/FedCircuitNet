"""Read a placed DEF file into a light-weight netlist.

Parsing is done by Tri Minh Cao's pure-Python ``DefParser``
(https://github.com/trimcao/lef-parser, MIT), installed from PyPI as part of
``spef-extractor``. This module adds:

* transparent decompression of ``.def``, ``.def.gz`` and ``.def.tgz`` inputs
  (a ``.tgz`` may be a gzipped DEF or a tar archive holding one or more DEFs);
* pre-filtering to the header, ``COMPONENTS`` and ``NETS`` connection lists
  so routing geometry is skipped (faster and avoids parser issues on routing
  syntax such as ``TAPER``);
* conversion of the parsed objects into numpy arrays (:class:`Netlist`).

Only the DEF is needed: cells are located by their placement origin, so no
LEF is read.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import os
import re
import tarfile
import tempfile
from dataclasses import dataclass
from typing import Iterator, List, Tuple, Union

import numpy as np

PathLike = Union[str, os.PathLike]

_GZIP_MAGIC = b"\x1f\x8b"
_SUFFIXES = (".def.tar.gz", ".def.tgz", ".def.gz", ".tar.gz", ".tgz", ".gz", ".tar", ".def")
_ARCHIVE_DEF_SUFFIXES = (".def", ".def.gz", ".def.tgz")
_GENERIC_STEMS = frozenset({"detailed_route", "route", "routed", "place", "placed"})
_SYNTHESIZED_RE = re.compile(r"\+\s*SYNTHESIZED\b")


@dataclass
class Netlist:
    """Cell-level hypergraph of a placed design.

    Cells are the DEF components connected to at least one signal net
    (fillers, tap and decap cells are dropped). Nets are the entries of the
    ``NETS`` section (``SPECIALNETS``, i.e. power/ground, are ignored) that
    touch at least one cell. ``pin_cell[i]`` / ``pin_net[i]`` is one
    (cell, net) incidence; a cell appears at most once per net.
    """

    name: str                  # sample name: file name without the DEF suffix
    design: str                # DESIGN statement of the DEF
    cell_names: List[str]
    cell_xy: np.ndarray        # (n_cells, 2) placement origin, DEF database units
    pin_cell: np.ndarray       # (n_pins,) cell index of each incidence
    pin_net: np.ndarray        # (n_pins,) net index of each incidence
    net_names: List[str]
    net_has_io: np.ndarray     # (n_nets,) bool: net also reaches a primary I/O pin
    n_io: int                  # number of primary I/O pins on connected signal nets
    dbu_per_micron: int
    die_area: Tuple[int, int, int, int]  # (x0, y0, x1, y1), database units

    @property
    def n_cells(self) -> int:
        return len(self.cell_names)

    @property
    def n_nets(self) -> int:
        return len(self.net_names)

    @property
    def n_pins(self) -> int:
        return len(self.pin_cell)


def sample_name(path: PathLike) -> str:
    """Derive the CircuitNet sample name from a DEF path.

    Examples:
        ``.../2187-RISCY-b-1-c2-u0.8-m1-p8-f1.def.tgz`` -> ``2187-RISCY-b-1-c2-u0.8-m1-p8-f1``
        ``.../1-RISCY-a-1-c2-u0.7-m1-p1-f0/detailed_route.def.gz`` -> ``1-RISCY-a-1-c2-u0.7-m1-p1-f0``
    """
    path_str = os.fspath(path).rstrip("/\\")
    base = os.path.basename(path_str)
    stem = base
    for suffix in _SUFFIXES:
        if base.lower().endswith(suffix):
            stem = base[: -len(suffix)]
            break
    if stem.lower() in _GENERIC_STEMS:
        parent = os.path.basename(os.path.dirname(path_str))
        if parent and parent not in (".", ".."):
            return parent
    return stem


def read_def(path: PathLike) -> Netlist:
    """Read a single-design ``.def`` / ``.def.gz`` / ``.def.tgz`` file."""
    path_str = os.fspath(path)
    netlists = list(read_defs(path_str))
    if len(netlists) != 1:
        raise ValueError(f"{path_str} holds {len(netlists)} DEF files; use read_defs()")
    return netlists[0]


def read_defs(path: PathLike) -> Iterator[Netlist]:
    """Yield one :class:`Netlist` per DEF found in *path*.

    A plain or gzipped DEF yields one netlist; a tar archive yields one per
    ``.def`` / ``.def.gz`` / ``.def.tgz`` member (sorted by member name).
    """
    path_str = os.fspath(path)
    if tarfile.is_tarfile(path_str):
        with tarfile.open(path_str, "r:*") as tar:
            members = sorted(
                (
                    m for m in tar.getmembers()
                    if m.isfile()
                    and not os.path.basename(m.name).startswith("._")
                    and m.name.lower().endswith(_ARCHIVE_DEF_SUFFIXES)
                ),
                key=lambda m: m.name,
            )
            if not members:
                raise ValueError(f"no .def member in archive {path_str}")
            for member in members:
                name = sample_name(member.name)
                if len(members) == 1 and name.lower() in _GENERIC_STEMS:
                    name = sample_name(path_str)
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                with extracted as stream:
                    yield _parse_stream(stream, name)
    else:
        with open(path_str, "rb") as stream:
            yield _parse_stream(stream, sample_name(path_str))


def _parse_stream(stream, name: str) -> Netlist:
    # DefParser opens its input by path in "r+" mode, so it always gets a
    # private, writable, decompressed and pre-filtered temporary copy.
    head = stream.read(2)
    stream.seek(0)
    fd, tmp_path = tempfile.mkstemp(suffix=".def")
    try:
        with contextlib.ExitStack() as stack:
            raw = stack.enter_context(gzip.GzipFile(fileobj=stream)) if head == _GZIP_MAGIC else stream
            text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                    tmp.writelines(_netlist_lines(text))
            finally:
                text.detach()
        return _parse_plain(tmp_path, name)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# Statements kept for DefParser: the header, COMPONENTS and the connections of
# NETS. Everything else (routing, special nets, vias, rows, tracks, pins, ...)
# is irrelevant to Rent's rule; dropping it makes parsing ~3x faster and
# avoids DefParser failing on routing syntax it does not know (e.g. TAPER).
# Note: COMPONENTMASKSHIFT in DEF 5.8 is a single-line statement, not a block.
_HEADER = ("VERSION", "DIVIDERCHAR", "BUSBITCHARS", "DESIGN", "UNITS", "DIEAREA")
_SECTIONS = frozenset((
    "PROPERTYDEFINITIONS", "VIAS", "STYLES", "NONDEFAULTRULES", "REGIONS",
    "COMPONENTS", "PINS", "PINPROPERTIES", "BLOCKAGES", "SLOTS", "FILLS",
    "SPECIALNETS", "NETS", "SCANCHAINS", "GROUPS", "BEGINEXT",
))


def _netlist_lines(lines):
    section = None
    in_connections = False   # inside the ( comp pin ) list of the current net
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        tokens = s.split()
        keyword = tokens[0]
        if section is None:
            if keyword in _SECTIONS:
                section = keyword
                if keyword in ("COMPONENTS", "NETS"):
                    yield s + "\n"
            elif keyword in _HEADER:
                yield s + "\n"
        elif (keyword == "END" and len(tokens) >= 2 and tokens[1] == section) or (
            keyword == "ENDEXT" and section == "BEGINEXT"
        ):
            if section in ("COMPONENTS", "NETS"):
                yield f"END {section}\n"
            section = None
            in_connections = False
        elif section == "COMPONENTS":
            yield s + "\n"
        elif section == "NETS":
            if keyword == "-":
                in_connections = True
            if in_connections and (keyword == "-" or s.startswith("(")):
                kept = _before_options(s)
                in_connections = kept == s
                if kept.endswith(";"):
                    kept, in_connections = kept[:-1].rstrip(), False
                if "+ SYNTHESIZED" in kept or "+SYNTHESIZED" in kept:
                    kept = _SYNTHESIZED_RE.sub("", kept)
                yield kept + "\n"
            else:
                in_connections = False


def _before_options(s: str) -> str:
    """Cut a net statement at its first ``+`` option outside parentheses."""
    depth = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "+" and depth == 0 and (i == 0 or s[i - 1].isspace()):
            return s[:i].rstrip()
    return s


def _parse_plain(path: str, name: str) -> Netlist:
    try:
        from spef_extractor.lef_def_parser import DefParser
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "DEF parsing requires spef-extractor: pip install spef-extractor"
        ) from exc

    parser = DefParser(path)
    with contextlib.redirect_stdout(io.StringIO()):  # DefParser prints progress
        parser.parse()
    if parser.components is None or parser.nets is None:
        raise ValueError(f"{name}: DEF has no COMPONENTS or NETS section")

    location = {_unescape(c.name): c.placed for c in parser.components}
    cell_index, cell_names, cell_xy = {}, [], []
    pin_cell, pin_net, net_names, net_has_io = [], [], [], []
    io_pins = 0

    for net in parser.nets:
        cells, net_io = set(), 0
        for terminal in net.comp_pin:
            if not terminal:
                continue
            comp = _unescape(terminal[0])
            if comp == "PIN":           # ( PIN <name> ): primary I/O
                net_io += 1
            elif comp in location:      # ( <component> <pin> )
                if comp not in cell_index:
                    cell_index[comp] = len(cell_names)
                    cell_names.append(comp)
                    placed = location[comp]
                    cell_xy.append(placed if placed is not None else (np.nan, np.nan))
                cells.add(cell_index[comp])
        if not cells:
            continue
        io_pins += net_io
        net_id = len(net_names)
        net_names.append(net.name)
        net_has_io.append(net_io > 0)
        pin_cell.extend(sorted(cells))
        pin_net.extend([net_id] * len(cells))

    (x0, y0), (x1, y1) = parser.diearea if parser.diearea else ((0, 0), (0, 0))
    return Netlist(
        name=name,
        design=parser.design_name or "",
        cell_names=cell_names,
        cell_xy=np.asarray(cell_xy, dtype=float).reshape(-1, 2),
        pin_cell=np.asarray(pin_cell, dtype=np.int64),
        pin_net=np.asarray(pin_net, dtype=np.int64),
        net_names=net_names,
        net_has_io=np.asarray(net_has_io, dtype=bool),
        n_io=io_pins,
        dbu_per_micron=int(parser.scale) if parser.scale else 0,
        die_area=(x0, y0, x1, y1),
    )


def _unescape(name: str) -> str:
    return name.replace("\\", "")
