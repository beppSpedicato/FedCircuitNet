"""Dataset wrapper attaching per-sample circuit metadata for FedEDA."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from .metadata import CircuitMetadata


class FedEDADataset(Dataset):
    """Wraps a client's base dataset to emit ``(feature, label, metadata)``.

    Each sample's metadata vector is a float64 tensor of shape ``(3,)``
    ordered as ``[p, sigma, circuit_size]``, looked up by ``design_col``
    from ``partition_df``.  Float64 precision is preserved so per-batch
    means match the float64 :class:`CircuitMetadataBounds` without float32
    rounding drift near ``v_min``.

    Args:
        base_dataset: Underlying client dataset returning ``(feature, label)``.
        partition_df: Partition DataFrame aligned positionally with
            ``base_dataset``.
        circuit_metadata: Mapping from stripped design name to
            :class:`CircuitMetadata`.
        design_col: Column in ``partition_df`` holding the design identifier.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        partition_df: pd.DataFrame,
        circuit_metadata: Dict[str, CircuitMetadata],
        design_col: str = "design_name",
    ) -> None:
        if design_col not in partition_df.columns:
            raise ValueError(
                f"Partition DataFrame is missing required column {design_col!r}; "
                f"found columns: {list(partition_df.columns)}"
            )
        if len(base_dataset) != len(partition_df):
            raise ValueError(
                f"Length mismatch between base_dataset ({len(base_dataset)}) "
                f"and partition_df ({len(partition_df)})."
            )
        if len(partition_df) == 0:
            raise ValueError("partition_df must be non-empty.")
        if partition_df[design_col].isna().any():
            raise ValueError(
                f"Partition DataFrame contains null values in column {design_col!r}."
            )

        design_names = partition_df[design_col].astype(str).str.strip().tolist()
        missing_designs = sorted({n for n in design_names if n not in circuit_metadata})
        if missing_designs:
            raise ValueError(
                f"Designs missing from circuit metadata: {missing_designs}. "
                f"Available designs: {sorted(circuit_metadata.keys())}"
            )

        self.base_dataset = base_dataset
        self.design_metadata: Dict[str, CircuitMetadata] = {
            name: circuit_metadata[name] for name in dict.fromkeys(design_names)
        }
        self.circuit_metadata: torch.Tensor = torch.tensor(
            [
                [
                    circuit_metadata[n].p,
                    circuit_metadata[n].sigma,
                    circuit_metadata[n].circuit_size,
                ]
                for n in design_names
            ],
            dtype=torch.float64,
        )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feature, label = self.base_dataset[idx]
        return feature, label, self.circuit_metadata[idx]
