"""Unit and analytical tests for the ``rents`` package.

Run with::

    python -m unittest discover -s rents -v
"""

from __future__ import annotations

import csv
import gzip
import io
import os
import random
import tarfile
import tempfile
import unittest
from pathlib import Path

from rents import (
    Netlist,
    compute_rent_parameters,
    read_def,
    read_defs,
    sample_name,
)
from rents.cli import CSV_COLUMNS, main as cli_main


def _has_mtkahypar() -> bool:
    try:
        import mtkahypar  # noqa: F401
        return True
    except ImportError:
        return False


def _make_def(
    cells,
    nets,
    *,
    design="synth",
    include_maskshift=False,
    include_taper=False,
    include_synthesized=False,
    include_fillers=True,
    include_specialnets=True,
    include_beginext=False,
    unplaced=False,
) -> str:
    """Build a valid DEF 5.8 string from ``cells=[(name, x, y)]`` and ``nets=[(name, [(c, p)...])]``."""
    lines = [
        "# synthetic DEF for testing",
        "VERSION 5.8 ;",
        'DIVIDERCHAR "/" ;',
        'BUSBITCHARS "[]" ;',
        f"DESIGN {design} ;",
        "UNITS DISTANCE MICRONS 2000 ;",
        "DIEAREA ( 0 0 ) ( 100000 100000 ) ;",
    ]
    if include_maskshift:
        lines.append("COMPONENTMASKSHIFT M1 M2 M3 ;")

    all_comps = list(cells)
    if include_fillers:
        all_comps.extend([("FILL_0", 0, 0), ("DECAP_1", 10, 10)])
    lines.append(f"COMPONENTS {len(all_comps)} ;")
    for cname, x, y in all_comps:
        if unplaced:
            lines.append(f"- {cname} INV_X1 + UNPLACED ;")
        else:
            lines.append(f"- {cname} INV_X1 + PLACED ( {x} {y} ) N ;")
    lines.append("END COMPONENTS # trailing comment")

    if include_specialnets:
        lines.extend([
            "SPECIALNETS 2 ;",
            "- VDD ( * VDD ) + USE POWER ;",
            "- VSS ( * VSS ) + USE GROUND ;",
            "END SPECIALNETS",
        ])

    lines.append(f"NETS {len(nets)} ;")
    for idx, (nname, terms) in enumerate(nets):
        lines.append(f"- {nname}")
        for comp, pin in terms:
            synth = " + SYNTHESIZED" if include_synthesized and comp != "PIN" else ""
            lines.append(f"  ( {comp} {pin}{synth} )")
        if include_taper and idx == 0:
            lines.append("  + ROUTED M2 ( 0 0 ) ( 100 * )")
            lines.append("    NEW M6 TAPER ( 100 0 ) ( * 200 ) VIA56")
            lines.append("  + USE SIGNAL ;")
        else:
            lines.append("  + USE SIGNAL ;")
    lines.append("END NETS")

    if include_beginext:
        lines.extend(["BEGINEXT", "  CREATOR test ;", "ENDEXT"])

    lines.append("END DESIGN")
    return "\n".join(lines) + "\n"


def _chain_def(n: int = 1024, **kwargs) -> str:
    """1D chain of *n* cells: every contiguous block has T = 2 => theoretical p = 0."""
    cells = [(f"c{i}", i * 100, 0) for i in range(n)]
    nets = [("n_io_l", [("PIN", "in"), ("c0", "A")])]
    for i in range(n - 1):
        nets.append((f"n{i}", [(f"c{i}", "Z"), (f"c{i + 1}", "A")]))
    nets.append(("n_io_r", [(f"c{n - 1}", "Z"), ("PIN", "out")]))
    return _make_def(cells, nets, **kwargs)


def _grid2d_def(side: int = 32, **kwargs) -> str:
    """2D square grid of ``side x side`` cells with perimeter I/Os => theoretical p = 0.5."""
    cells = [(f"c_{r}_{c}", c * 100, r * 100) for r in range(side) for c in range(side)]
    nets = []
    for r in range(side):
        nets.append((f"io_w_{r}", [("PIN", f"w{r}"), (f"c_{r}_0", "W")]))
        nets.append((f"io_e_{r}", [(f"c_{r}_{side - 1}", "E"), ("PIN", f"e{r}")]))
    for c in range(side):
        nets.append((f"io_s_{c}", [("PIN", f"s{c}"), (f"c_0_{c}", "S")]))
        nets.append((f"io_n_{c}", [(f"c_{side - 1}_{c}", "N"), ("PIN", f"n{c}")]))
    for r in range(side):
        for c in range(side):
            if c + 1 < side:
                nets.append((f"h_{r}_{c}", [(f"c_{r}_{c}", "E"), (f"c_{r}_{c + 1}", "W")]))
            if r + 1 < side:
                nets.append((f"v_{r}_{c}", [(f"c_{r}_{c}", "N"), (f"c_{r + 1}_{c}", "S")]))
    return _make_def(cells, nets, **kwargs)


def _random_def(n: int = 1024, n_nets: int = 2048, seed: int = 42, **kwargs) -> str:
    """Random 2-pin netlist: almost every net leaves small blocks => theoretical p ~ 1."""
    rng = random.Random(seed)
    cells = [(f"c{i}", (i % 32) * 100, (i // 32) * 100) for i in range(n)]
    nets = []
    # Guarantee every cell is connected to at least one net
    for i in range(n):
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        nets.append((f"r{i}", [(f"c{i}", "Z"), (f"c{j}", "A")]))
    for k in range(n, n_nets):
        a, b = rng.sample(range(n), 2)
        nets.append((f"r{k}", [(f"c{a}", "Z"), (f"c{b}", "A")]))
    return _make_def(cells, nets, **kwargs)


class TestAnalyticalRent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_1d_chain_placement(self):
        p = self.root / "chain.def"
        p.write_text(_chain_def(1024))
        res = compute_rent_parameters(p, method="placement", min_block_cells=4, max_block_fraction=1 / 8)
        self.assertAlmostEqual(res.p, 0.0, places=5)
        self.assertAlmostEqual(res.t, 2.0, places=5)
        self.assertEqual(res.n_cells, 1024)
        self.assertEqual(res.n_io, 2)

    def test_2d_grid_placement(self):
        p = self.root / "grid2d.def"
        p.write_text(_grid2d_def(32))
        res = compute_rent_parameters(p, method="placement", min_block_cells=4, max_block_fraction=1 / 16)
        self.assertGreater(res.p, 0.45)
        self.assertLess(res.p, 0.55)
        self.assertGreater(res.r2, 0.995)

    def test_random_graph_high_exponent(self):
        p = self.root / "rand.def"
        p.write_text(_random_def(1024, 2048))
        res = compute_rent_parameters(p, method="placement", min_block_cells=4, max_block_fraction=1 / 16)
        self.assertGreater(res.p, 0.90)
        self.assertLess(res.p, 1.02)

    @unittest.skipUnless(_has_mtkahypar(), "mtkahypar not installed")
    def test_mincut_2d_grid_and_determinism(self):
        p = self.root / "grid2d_mc.def"
        p.write_text(_grid2d_def(32))
        r1 = compute_rent_parameters(p, method="mincut", min_block_cells=4, max_block_fraction=1 / 16, seed=7)
        r2 = compute_rent_parameters(p, method="mincut", min_block_cells=4, max_block_fraction=1 / 16, seed=7)
        self.assertGreater(r1.p, 0.45)
        self.assertLess(r1.p, 0.56)
        self.assertEqual(r1.p, r2.p)
        self.assertEqual(r1.t, r2.t)


class TestDefReaderAndArchives(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sample_name_conventions(self):
        self.assertEqual(sample_name("/a/b/2187-RISCY-b-1-c2-u0.8-m1-p8-f1.def.tgz"), "2187-RISCY-b-1-c2-u0.8-m1-p8-f1")
        self.assertEqual(sample_name(Path("data/1-RISCY-a-1-c2-u0.7-m1-p1-f0/detailed_route.def.gz")), "1-RISCY-a-1-c2-u0.7-m1-p1-f0")
        self.assertEqual(sample_name("detailed_route.def.gz"), "detailed_route")
        self.assertEqual(sample_name("dir/my_chip.def"), "my_chip")

    def test_def58_edge_cases(self):
        text = _chain_def(
            64,
            include_maskshift=True,
            include_taper=True,
            include_synthesized=True,
            include_beginext=True,
        )
        # Add an escaped component name and a dangling PIN-only net
        text = text.replace("- c0 INV_X1", r"- c\[0\] INV_X1").replace("( c0 ", r"( c\[0\] ")
        text = text.replace("NETS 65 ;", "NETS 66 ;\n- dangling_io\n  ( PIN orphan ) ;")
        p = self.root / "edge.def"
        p.write_text(text)

        nl = read_def(p)
        self.assertEqual(nl.n_cells, 64)
        self.assertEqual(nl.n_nets, 65)
        self.assertEqual(nl.n_io, 2)  # orphan PIN-only net must NOT be counted
        self.assertIn("c[0]", nl.cell_names)

    def test_gzip_and_tar_archives(self):
        def_bytes = _chain_def(64).encode("utf-8")

        # 1) gzipped DEF with .def.tgz extension
        gz_tgz = self.root / "sample_gz.def.tgz"
        gz_tgz.write_bytes(gzip.compress(def_bytes))
        nl = read_def(gz_tgz)
        self.assertEqual(nl.name, "sample_gz")
        self.assertEqual(nl.n_cells, 64)

        # 2) tar.gz with single generic member detailed_route.def -> inherits archive stem
        single_tar = self.root / "sample_single.def.tgz"
        with tarfile.open(single_tar, "w:gz") as tf:
            ti = tarfile.TarInfo("detailed_route.def")
            ti.size = len(def_bytes)
            tf.addfile(ti, io.BytesIO(def_bytes))
        nl = read_def(single_tar)
        self.assertEqual(nl.name, "sample_single")

        # 3) multi-DEF tar.gz with nested .def.gz + macOS ._junk.def
        multi_tar = self.root / "batch.tar.gz"
        gz_bytes = gzip.compress(def_bytes)
        with tarfile.open(multi_tar, "w:gz") as tf:
            for name, payload in [
                ("._junk.def", b"\x00\x05\x16\x07binary"),
                ("s2/detailed_route.def.gz", gz_bytes),
                ("s1.def", def_bytes),
            ]:
                ti = tarfile.TarInfo(name)
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
        nls = list(read_defs(multi_tar))
        self.assertEqual([n.name for n in nls], ["s1", "s2"])
        with self.assertRaises(ValueError):
            read_def(multi_tar)

        # 4) empty tar archive raises ValueError
        empty_tar = self.root / "empty.tar.gz"
        with tarfile.open(empty_tar, "w:gz") as tf:
            ti = tarfile.TarInfo("notes.txt")
            ti.size = 2
            tf.addfile(ti, io.BytesIO(b"hi"))
        with self.assertRaises(ValueError):
            list(read_defs(empty_tar))

    def test_unplaced_and_parameter_validation(self):
        p = self.root / "unplaced.def"
        p.write_text(_chain_def(64, unplaced=True))
        with self.assertRaises(ValueError):
            compute_rent_parameters(p, method="placement", min_block_cells=4, max_block_fraction=0.5)
        if _has_mtkahypar():
            r = compute_rent_parameters(p, method="mincut", min_block_cells=4, max_block_fraction=0.5)
            self.assertAlmostEqual(r.p, 0.0, places=3)

        p2 = self.root / "small.def"
        p2.write_text(_chain_def(64))
        with self.assertRaises(ValueError):
            compute_rent_parameters(p2, method="bogus")
        with self.assertRaises(ValueError):
            compute_rent_parameters(p2, min_block_cells=0)
        with self.assertRaises(ValueError):
            compute_rent_parameters(p2, max_block_fraction=0)
        with self.assertRaises(ValueError):
            compute_rent_parameters(p2, max_block_fraction=1.5)
        with self.assertRaises(ValueError):
            compute_rent_parameters(p2, epsilon=0)
        # Default bounds (min=4, max=N/64=1) leave < 2 levels for 64 cells
        with self.assertRaises(ValueError):
            compute_rent_parameters(p2)


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_recursive_workers_and_csv(self):
        sub = self.root / "data" / "1-SYNTH-a"
        sub.mkdir(parents=True)
        (sub / "detailed_route.def.gz").write_bytes(gzip.compress(_grid2d_def(16).encode()))
        (self.root / "data" / "2-SYNTH-b.def").write_text(_chain_def(256))
        out_csv = self.root / "out" / "rents.csv"

        rc = cli_main([
            str(self.root / "data"),
            "--min-block-cells", "4",
            "--max-block-fraction", "0.25",
            "--workers", "2",
            "--csv", str(out_csv),
        ])
        self.assertEqual(rc, 0)
        with open(out_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            self.assertEqual(list(rows[0].keys()), CSV_COLUMNS)
        by_name = {r["filename"]: r for r in rows}
        self.assertEqual(set(by_name), {"1-SYNTH-a", "2-SYNTH-b"})
        self.assertAlmostEqual(float(by_name["2-SYNTH-b"]["rent_p"]), 0.0, places=4)
        self.assertGreater(float(by_name["1-SYNTH-a"]["rent_p"]), 0.45)

    def test_cli_partial_failure_returns_nonzero(self):
        good = self.root / "good.def"
        good.write_text(_chain_def(256))
        bad = self.root / "bad.def"
        bad.write_text("NOT A DEF FILE\n")
        out_csv = self.root / "res.csv"

        rc = cli_main([
            str(good), str(bad),
            "--min-block-cells", "4",
            "--max-block-fraction", "0.25",
            "--csv", str(out_csv),
        ])
        self.assertEqual(rc, 1)
        with open(out_csv, newline="", encoding="utf-8") as f:
            rows = {r["filename"]: r for r in csv.DictReader(f)}
        self.assertEqual(rows["good"]["error"], "")
        self.assertNotEqual(rows["bad.def"]["error"], "")


if __name__ == "__main__":
    unittest.main()
