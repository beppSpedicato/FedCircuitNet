"""Rent's rule parameters of a placed netlist.

Rent's rule (Landman & Russo, 1971) relates the number of external terminals
``T`` of a block of a circuit to the number of cells ``G`` it contains::

    T = t * G ** p

``p`` is the Rent exponent (interconnect complexity / locality, typically
0.5-0.75 for random logic) and ``t`` (also written ``k`` in some papers such
as RentCon) is the Rent coefficient (average terminals per cell).

The netlist is split by recursive bisection into 2, 4, 8, ... blocks. At each
level, ``T`` of a block is the number of nets with a cell inside it and either
a cell outside it or a primary I/O pin. ``p`` and ``t`` are the slope and the
intercept of a least-squares line through the per-level averages
``(log mean G, log mean T)`` (Landman & Russo). The top levels, where ``T``
saturates because a chip has only so many I/O pins (Rent's "region II"), and
the smallest blocks are left out of the fit.

Two bisection methods are available:

* ``"placement"`` (default) - split every block at the median cell location
  across its longer side. Uses the placement stored in the DEF, needs only
  numpy, is deterministic and takes about a second per CircuitNet design.
  Because the placer has already clustered connected cells, this measures the
  locality of the actual layout: it varies with the placement settings of a
  sample, and is an upper bound on the intrinsic exponent.
* ``"mincut"`` - split every block with the Mt-KaHyPar min-cut hypergraph
  partitioner (``pip install mtkahypar``), the classic way of measuring the
  intrinsic Rent exponent of the netlist, independent of its placement.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple, Union

import numpy as np

from .def_reader import Netlist, PathLike, read_def

METHODS = ("placement", "mincut")


@dataclass
class RentResult:
    name: str                  # sample name (DEF file name without suffix)
    p: float                   # Rent exponent
    t: float                   # Rent coefficient (terminals per cell, from the fit)
    r2: float                  # coefficient of determination of the log-log fit
    n_cells: int
    n_nets: int
    n_io: int
    avg_pins_per_cell: float   # mean nets per cell, an empirical estimate of t
    method: str
    levels: List[Dict] = field(default_factory=list, repr=False)

    def as_dict(self, with_levels: bool = False) -> Dict:
        d = asdict(self)
        if not with_levels:
            d.pop("levels")
        return d


def compute_rent_parameters(
    source: Union[PathLike, Netlist],
    method: str = "placement",
    min_block_cells: float = 4.0,
    max_block_fraction: float = 1.0 / 64,
    seed: int = 0,
    threads: int = 1,
    epsilon: float = 0.03,
) -> RentResult:
    """Return the Rent parameters of a DEF file (path) or of a :class:`Netlist`.

    Args:
        source: path to a ``.def`` / ``.def.gz`` / ``.def.tgz`` file, or a
            netlist returned by :func:`rents.read_def`.
        method: ``"placement"`` or ``"mincut"`` (see the module docstring).
        min_block_cells: bisection stops, and the fit starts, at levels whose
            mean block size is at least this many cells (must be >= 1).
        max_block_fraction: levels whose mean block holds more than this
            fraction of all cells are left out of the fit (region II, in (0, 1]).
        seed, threads, epsilon: ``"mincut"`` only - partitioner seed, number
            of threads and allowed block imbalance in (0, 1).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if min_block_cells < 1.0:
        raise ValueError(f"min_block_cells must be >= 1, got {min_block_cells}")
    if not (0.0 < max_block_fraction <= 1.0):
        raise ValueError(f"max_block_fraction must be in (0, 1], got {max_block_fraction}")
    if not (0.0 < epsilon < 1.0):
        raise ValueError(f"epsilon must be in (0, 1), got {epsilon}")

    netlist = read_def(source) if isinstance(source, (str, os.PathLike)) else source
    if netlist.n_cells < 2:
        raise ValueError(f"{netlist.name}: fewer than two connected cells")

    if method == "placement":
        if np.isnan(netlist.cell_xy).any():
            raise ValueError(f"{netlist.name}: unplaced cells, use method='mincut'")
        split = _split_by_placement
    else:
        split = _MinCutSplitter(seed=seed, threads=threads, epsilon=epsilon)

    levels = []
    block = np.zeros(netlist.n_cells, dtype=np.int64)
    level = 0
    while True:
        cells, terminals = block_terminals(netlist, block)
        used = cells > 0
        levels.append({
            "level": level,
            "n_blocks": int(used.sum()),
            "mean_cells": float(cells[used].mean()),
            "mean_terminals": float(terminals[used].mean()),
        })
        if cells.max() <= 1 or levels[-1]["mean_cells"] / 2 < min_block_cells:
            break
        block = 2 * block + split(netlist, block)
        level += 1

    p, t, r2 = fit_rent(levels, netlist.n_cells, min_block_cells, max_block_fraction)
    return RentResult(
        name=netlist.name,
        p=p,
        t=t,
        r2=r2,
        n_cells=netlist.n_cells,
        n_nets=netlist.n_nets,
        n_io=netlist.n_io,
        avg_pins_per_cell=netlist.n_pins / netlist.n_cells,
        method=method,
        levels=levels,
    )


def block_terminals(netlist: Netlist, block: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cells ``G`` and external terminals ``T`` of every block.

    ``block[c]`` is the block id of cell ``c``. A net is a terminal of each
    block it touches if it touches more than one block or a primary I/O.
    """
    n_blocks = int(block.max()) + 1
    key = np.unique(netlist.pin_net * n_blocks + block[netlist.pin_cell])
    net, blk = np.divmod(key, n_blocks)              # distinct (net, block) pairs
    spans = np.bincount(net, minlength=netlist.n_nets)
    external = (spans > 1) | netlist.net_has_io
    terminals = np.bincount(blk, weights=external[net], minlength=n_blocks)
    cells = np.bincount(block, minlength=n_blocks)
    return cells, terminals


def fit_rent(
    levels: List[Dict],
    n_cells: int,
    min_block_cells: float,
    max_block_fraction: float,
) -> Tuple[float, float, float]:
    """Least-squares fit of ``log T = log t + p log G`` on the level averages."""
    g = np.array([lv["mean_cells"] for lv in levels])
    t = np.array([lv["mean_terminals"] for lv in levels])
    tol = 1e-9  # mean block sizes are often exactly N / 2**level
    use = (
        (g >= min_block_cells * (1 - tol))
        & (g <= max_block_fraction * n_cells * (1 + tol))
        & (t > 0)
    )
    for lv, u in zip(levels, use):
        lv["in_fit"] = bool(u)
    if use.sum() < 2:
        raise ValueError(
            f"only {int(use.sum())} level(s) between {min_block_cells} and "
            f"{max_block_fraction * n_cells:.0f} cells per block; design too small "
            "for these fit bounds"
        )
    x, y = np.log(g[use]), np.log(t[use])
    p, log_t = np.polyfit(x, y, 1)
    residual = y - (p * x + log_t)
    total = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - (residual ** 2).sum() / total if total > 0 else 1.0
    return float(p), float(np.exp(log_t)), float(r2)


def _split_by_placement(netlist: Netlist, block: np.ndarray) -> np.ndarray:
    """Median cut of every block across the longer side of its cells' bounding box."""
    n_blocks = int(block.max()) + 1
    x, y = netlist.cell_xy[:, 0], netlist.cell_xy[:, 1]
    lo = np.full((2, n_blocks), np.inf)
    hi = np.full((2, n_blocks), -np.inf)
    for axis, v in enumerate((x, y)):
        np.minimum.at(lo[axis], block, v)
        np.maximum.at(hi[axis], block, v)
    wide = (hi[0] - lo[0]) >= (hi[1] - lo[1])
    coord = np.where(wide[block], x, y)
    other = np.where(wide[block], y, x)

    # Sort by block, then primary split axis, breaking same-row ties along the orthogonal axis.
    order = np.lexsort((other, coord, block))
    sorted_block = block[order]
    rank = np.arange(len(block)) - np.searchsorted(sorted_block, sorted_block)
    size = np.bincount(block, minlength=n_blocks)[sorted_block]
    side = np.empty(len(block), dtype=np.int64)
    side[order] = rank >= size // 2
    return side


class _MinCutSplitter:
    """Min-cut bisection of every block with Mt-KaHyPar."""

    _initializer = None   # Mt-KaHyPar may be initialised once per process

    def __init__(self, seed: int, threads: int, epsilon: float):
        try:
            import mtkahypar
        except ImportError as exc:  # pragma: no cover
            raise ImportError("method='mincut' needs: pip install 'mtkahypar>=1.5'") from exc
        if _MinCutSplitter._initializer is None:
            _MinCutSplitter._initializer = mtkahypar.initialize(threads, False)
        mtkahypar.set_seed(seed)
        self._mtk = _MinCutSplitter._initializer
        self._ctx = self._mtk.context_from_preset(mtkahypar.PresetType.DETERMINISTIC)
        self._ctx.set_partitioning_parameters(2, epsilon, mtkahypar.Objective.CUT)
        self._ctx.logging = False

    def __call__(self, netlist: Netlist, block: np.ndarray) -> np.ndarray:
        side = np.zeros(len(block), dtype=np.int64)
        local = np.empty(len(block), dtype=np.int64)
        cell_order = np.argsort(block, kind="stable")
        cell_bounds = np.searchsorted(block[cell_order], np.arange(block.max() + 2))

        pin_block = block[netlist.pin_cell]
        pin_order = np.lexsort((netlist.pin_net, pin_block))
        pin_bounds = np.searchsorted(pin_block[pin_order], np.arange(block.max() + 2))

        for b in range(len(cell_bounds) - 1):
            cells = cell_order[cell_bounds[b]:cell_bounds[b + 1]]
            if len(cells) < 2:
                continue
            local[cells] = np.arange(len(cells))
            pins = pin_order[pin_bounds[b]:pin_bounds[b + 1]]
            edges = _hyperedges(netlist.pin_net[pins], local[netlist.pin_cell[pins]])
            part = self._bisect(len(cells), edges)
            side[cells] = part
        return side

    def _bisect(self, n: int, edges: List[List[int]]) -> np.ndarray:
        if n < 4 or not edges:   # nothing to optimise: split in index order
            return (np.arange(n) >= n // 2).astype(np.int64)
        hg = self._mtk.create_hypergraph(self._ctx, n, len(edges), edges)
        return np.asarray(hg.partition(self._ctx).get_partition(), dtype=np.int64)


def _hyperedges(nets: np.ndarray, cells: np.ndarray) -> List[List[int]]:
    """Group the (net, cell) pins of a block, sorted by net, into hyperedges of >= 2 cells."""
    if len(nets) == 0:
        return []
    starts = np.flatnonzero(np.r_[True, nets[1:] != nets[:-1]])
    groups = np.split(cells, starts[1:])
    return [g.tolist() for g in groups if len(g) > 1]
