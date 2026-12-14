"""Command line: ``python -m rents <DEF files or directories> [options]``.

Prints one line per DEF and optionally writes a CSV whose ``filename`` column
matches the CircuitNet sample names used in ``files/*.csv``, so the Rent
parameters can be merged into the metadata with ``pandas.merge``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional

from .def_reader import read_defs
from .rent import METHODS, compute_rent_parameters

_DEF_EXTENSIONS = (".def", ".def.gz", ".def.tgz", ".tgz", ".tar.gz", ".tar")
CSV_COLUMNS = [
    "filename", "rent_p", "rent_t", "rent_r2",
    "n_cells", "n_nets", "n_io", "avg_pins_per_cell", "method", "error",
]


def _expand(paths: List[str]) -> List[str]:
    files = []
    for path in paths:
        if os.path.isdir(path):
            found = []
            for root, dirs, filenames in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for fname in sorted(filenames):
                    if fname.startswith("."):
                        continue
                    if fname.lower().endswith(_DEF_EXTENSIONS):
                        found.append(os.path.join(root, fname))
            files.extend(found)
        else:
            files.append(path)
    return files


def _process(path: str, kwargs: dict) -> List[dict]:
    """Rent parameters of every DEF in *path*; failures become rows with an error."""
    rows = []
    try:
        for netlist in read_defs(path):
            try:
                r = compute_rent_parameters(netlist, **kwargs)
                rows.append({
                    "filename": r.name,
                    "rent_p": r.p,
                    "rent_t": r.t,
                    "rent_r2": r.r2,
                    "n_cells": r.n_cells,
                    "n_nets": r.n_nets,
                    "n_io": r.n_io,
                    "avg_pins_per_cell": r.avg_pins_per_cell,
                    "method": r.method,
                    "levels": r.levels,
                })
            except Exception as exc:  # keep going on a bad sample
                rows.append({"filename": netlist.name, "error": repr(exc)})
    except Exception as exc:
        rows.append({"filename": os.path.basename(path), "error": repr(exc)})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m rents",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("paths", nargs="+", help=".def / .def.gz / .def.tgz files or directories")
    ap.add_argument("--method", choices=METHODS, default="placement")
    ap.add_argument(
        "--min-block-cells", type=float, default=None,
        help="smallest mean block size used in the fit",
    )
    ap.add_argument(
        "--max-block-fraction", type=float, default=None,
        help="largest mean block size used in the fit, as a fraction of all cells",
    )
    ap.add_argument("--seed", type=int, default=0, help="mincut only")
    ap.add_argument("--threads", type=int, default=1, help="mincut only")
    ap.add_argument("--workers", type=int, default=1, help="DEF files processed in parallel")
    ap.add_argument("--csv", help="write the results to this CSV file")
    ap.add_argument("--levels", action="store_true", help="also print the per-level (G, T) table")
    args = ap.parse_args(argv)

    kwargs = {"method": args.method, "seed": args.seed, "threads": args.threads}
    if args.min_block_cells is not None:
        kwargs["min_block_cells"] = args.min_block_cells
    if args.max_block_fraction is not None:
        kwargs["max_block_fraction"] = args.max_block_fraction

    files = _expand(args.paths)
    if not files:
        ap.error("no DEF files found")

    n_failed = 0
    with contextlib.ExitStack() as stack:
        if args.workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(args.workers))
            results = pool.map(_process, files, [kwargs] * len(files))
        else:
            results = (_process(f, kwargs) for f in files)

        writer, out = None, None
        if args.csv:
            parent = os.path.dirname(os.path.abspath(args.csv))
            if parent:
                os.makedirs(parent, exist_ok=True)
            out = stack.enter_context(open(args.csv, "w", newline="", encoding="utf-8"))
            writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()

        for rows in results:
            for row in rows:
                if "error" in row:
                    n_failed += 1
                    print(f"{row['filename']}: ERROR {row['error']}", file=sys.stderr)
                else:
                    print(
                        f"{row['filename']}: p={row['rent_p']:.4f} t={row['rent_t']:.4f} "
                        f"r2={row['rent_r2']:.4f} cells={row['n_cells']} nets={row['n_nets']} "
                        f"io={row['n_io']}"
                    )
                    if args.levels:
                        for lv in row["levels"]:
                            print("    " + json.dumps(lv))
                if writer:
                    writer.writerow(row)
                    out.flush()
    return 1 if n_failed else 0
