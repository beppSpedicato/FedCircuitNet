"""Circuit metadata loading and bounds aggregation for FedEDA.

FedEDA modulates each client's proximal regularization weight using three
per-design circuit attributes loaded from an external CSV:

    * ``design_name`` -- circuit design identifier matching ``metadata_df``
    * ``p`` -- Rent's parameter (pin-to-gate scaling exponent)
    * ``sigma`` -- net-degree / fanout spread metric
    * ``circuit_size`` -- circuit size (e.g. cell/instance count or area)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd


REQUIRED_CIRCUIT_METADATA_COLUMNS = ("design_name", "p", "sigma", "circuit_size")


@dataclass(frozen=True)
class CircuitMetadata:
    """Per-design EDA circuit metadata used by FedEDA."""

    design_name: str
    p: float
    sigma: float
    circuit_size: float


@dataclass(frozen=True)
class CircuitMetadataBounds:
    """Min/max bounds of circuit metadata across a client or the federation."""

    p_min: float
    p_max: float
    sigma_min: float
    sigma_max: float
    circuit_size_min: float
    circuit_size_max: float

    def __post_init__(self) -> None:
        for attr, lo, hi in (
            ("p", self.p_min, self.p_max),
            ("sigma", self.sigma_min, self.sigma_max),
            ("circuit_size", self.circuit_size_min, self.circuit_size_max),
        ):
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(
                    f"CircuitMetadataBounds for {attr!r} must be finite, got [{lo}, {hi}]."
                )
            if lo > hi:
                raise ValueError(
                    f"CircuitMetadataBounds for {attr!r} has min > max: {lo} > {hi}."
                )

    @classmethod
    def from_metadata(
        cls, items: Iterable[CircuitMetadata]
    ) -> "CircuitMetadataBounds":
        """Compute per-attribute min/max bounds over an iterable of entries."""
        entries = list(items)
        if not entries:
            raise ValueError(
                "Cannot compute CircuitMetadataBounds from an empty collection."
            )
        return cls(
            p_min=float(min(m.p for m in entries)),
            p_max=float(max(m.p for m in entries)),
            sigma_min=float(min(m.sigma for m in entries)),
            sigma_max=float(max(m.sigma for m in entries)),
            circuit_size_min=float(min(m.circuit_size for m in entries)),
            circuit_size_max=float(max(m.circuit_size for m in entries)),
        )

    @classmethod
    def merge(
        cls, bounds: Sequence["CircuitMetadataBounds"]
    ) -> "CircuitMetadataBounds":
        """Aggregate per-client bounds into global federation-wide bounds."""
        if not bounds:
            raise ValueError(
                "Cannot merge CircuitMetadataBounds from an empty sequence."
            )
        return cls(
            p_min=float(min(b.p_min for b in bounds)),
            p_max=float(max(b.p_max for b in bounds)),
            sigma_min=float(min(b.sigma_min for b in bounds)),
            sigma_max=float(max(b.sigma_max for b in bounds)),
            circuit_size_min=float(min(b.circuit_size_min for b in bounds)),
            circuit_size_max=float(max(b.circuit_size_max for b in bounds)),
        )


def load_circuit_metadata_csv(path: str) -> Dict[str, CircuitMetadata]:
    """Load and validate a per-design circuit metadata CSV.

    Args:
        path: Path to a CSV containing columns ``design_name``, ``p``,
            ``sigma``, and ``circuit_size``.

    Returns:
        Dictionary mapping stripped ``design_name`` to :class:`CircuitMetadata`.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Circuit metadata CSV not found: {path!r}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Circuit metadata CSV {path!r} is empty.") from exc

    stripped_cols = [str(c).strip() for c in df.columns]
    if len(stripped_cols) != len(set(stripped_cols)):
        seen = set()
        dup_cols = []
        for col in stripped_cols:
            if col in seen and col not in dup_cols:
                dup_cols.append(col)
            seen.add(col)
        raise ValueError(
            f"Circuit metadata CSV {path!r} contains duplicate column names "
            f"after stripping whitespace: {dup_cols}"
        )
    df.columns = stripped_cols

    missing = [c for c in REQUIRED_CIRCUIT_METADATA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Circuit metadata CSV {path!r} is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    if df.empty:
        raise ValueError(f"Circuit metadata CSV {path!r} contains no rows.")

    if df["design_name"].isna().any():
        raise ValueError(
            f"Circuit metadata CSV {path!r} contains null values in 'design_name'."
        )
    design_names = df["design_name"].astype(str).str.strip()
    if (design_names == "").any():
        raise ValueError(
            f"Circuit metadata CSV {path!r} contains empty values in 'design_name'."
        )
    duplicates = design_names[design_names.duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(
            f"Circuit metadata CSV {path!r} contains duplicate 'design_name' "
            f"entries: {duplicates}"
        )

    numeric_cols: Dict[str, np.ndarray] = {}
    for col in ("p", "sigma", "circuit_size"):
        if pd.api.types.is_bool_dtype(df[col]):
            raise ValueError(
                f"Circuit metadata CSV {path!r} contains boolean values "
                f"in numeric column {col!r}."
            )
        try:
            series = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Circuit metadata CSV {path!r} contains non-numeric values "
                f"in column {col!r}."
            ) from exc
        values = series.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Circuit metadata CSV {path!r} contains NaN or infinite values "
                f"in column {col!r}."
            )
        numeric_cols[col] = values

    metadata: Dict[str, CircuitMetadata] = {}
    for name, p_val, sigma_val, size_val in zip(
        design_names.tolist(),
        numeric_cols["p"].tolist(),
        numeric_cols["sigma"].tolist(),
        numeric_cols["circuit_size"].tolist(),
    ):
        metadata[name] = CircuitMetadata(
            design_name=name,
            p=float(p_val),
            sigma=float(sigma_val),
            circuit_size=float(size_val),
        )

    return metadata
