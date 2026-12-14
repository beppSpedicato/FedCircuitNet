"""Rent's rule parameters (exponent ``p``, coefficient ``t``) from DEF files.

    >>> from rents import compute_rent_parameters
    >>> r = compute_rent_parameters("1-RISCY-a-1-c2-u0.7-m1-p1-f0.def.tgz")
    >>> r.p, r.t

Command line: ``python -m rents <def files or directories> [--csv out.csv]``.
"""

from .def_reader import Netlist, read_def, read_defs, sample_name
from .rent import METHODS, RentResult, block_terminals, compute_rent_parameters, fit_rent

__all__ = [
    "METHODS",
    "Netlist",
    "RentResult",
    "block_terminals",
    "compute_rent_parameters",
    "fit_rent",
    "read_def",
    "read_defs",
    "sample_name",
]
