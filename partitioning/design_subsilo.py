from typing import Any, List

import numpy as np
import pandas as pd

from .base import FedChipPartitioner


class DesignSubsiloPartitioner(FedChipPartitioner):
    """Design-only silos, each split into Dirichlet-skewed sub-silos.

    :class:`~partitioning.feature_hierarchical.FeatureHierarchicalPartitioner`
    with ``features: [design_name]`` yields one leaf per design; once
    ``n_partitions`` exceeds the number of designs, the surplus clients
    start empty and are filled by the FedChip spillover alone, i.e. with a
    random mix of every design.  Here the surplus is instead spent *inside*
    the designs: every design owns ``n_partitions // n_designs`` clients
    (the ``n_partitions % n_designs`` extra ones go to the largest
    designs), so 4 designs and 20 clients give 5 sub-silos per design.

    A design's rows are shuffled and dealt to its sub-silos in proportions
    drawn from a fresh ``Dirichlet(subsilo_alpha)``.  The default
    (``50``) keeps sub-silos of a design close to equal in size, with only
    a few percent of jitter; lower it for real quantity skew.  No other
    metadata column is consulted, so within a design every sub-silo is a
    random sample of that design's clock / utilization / ... mix.  ``min_samples`` rows per
    sub-silo are reserved before the draw so a small weight cannot leave a
    client empty.

    The sub-silos are the groups handed to the FedChip ownership +
    Dirichlet spillover stage of
    :class:`~partitioning.base.FedChipPartitioner`, but the spillover is
    off by default (``cluster_share=1.0``) so every client holds exactly
    one design; lower ``cluster_share`` to leak the rest to other clients.

    Args:
        n_partitions: Number of clients; must be at least the number of
            designs.
        feature: Column defining the silos.  Default ``"design_name"``.
        subsilo_alpha: Concentration of the per-design Dirichlet over its
            sub-silos.  Smaller => more uneven sub-silo sizes; large values
            approach an even split.  Default ``50.0``.
        min_samples: Rows guaranteed to every sub-silo before the
            Dirichlet draw.  Default ``10``.
        cluster_share: Fraction of each sub-silo kept by its owner client.
            Default ``1.0`` (no spillover).
        dirichlet_alpha: Concentration of the spillover Dirichlet.
            Default ``0.5``.
        random_state: Seed for the sub-silo split and the spillover.
        preprocessing: See
            :class:`~partitioning.base.DatasetPartitioner`.
    """

    def __init__(
        self,
        n_partitions: int,
        feature: str = "design_name",
        subsilo_alpha: float = 50.0,
        min_samples: int = 10,
        cluster_share: float = 1.0,
        dirichlet_alpha: float = 0.5,
        random_state: int = 42,
        preprocessing: Any = None,
        **kwargs,
    ) -> None:
        super().__init__(
            n_partitions,
            cluster_share=cluster_share,
            dirichlet_alpha=dirichlet_alpha,
            random_state=random_state,
            preprocessing=preprocessing,
        )
        if subsilo_alpha <= 0:
            raise ValueError(f"subsilo_alpha must be > 0, got {subsilo_alpha}")
        if min_samples < 0:
            raise ValueError(f"min_samples must be >= 0, got {min_samples}")
        self.feature = feature
        self.subsilo_alpha = float(subsilo_alpha)
        self.min_samples = int(min_samples)
        self.stratify_cols: List[str] = [feature]

    def _subsilo_counts(self, sizes: np.ndarray) -> np.ndarray:
        """Sub-silos per silo: an even share, the remainder to the largest."""
        alloc = np.full(len(sizes), self.n_partitions // len(sizes), dtype=int)
        largest = np.argsort(-sizes, kind="stable")
        alloc[largest[: self.n_partitions % len(sizes)]] += 1
        return alloc

    def _assign_groups(self, df: pd.DataFrame) -> np.ndarray:
        if self.feature not in df.columns:
            raise ValueError(
                f"feature {self.feature!r} missing from DataFrame. "
                f"Available: {list(df.columns)}"
            )

        silos = [g.index.to_numpy() for _, g in df.groupby(self.feature, sort=True, observed=True)]
        if self.n_partitions < len(silos):
            raise ValueError(
                f"n_partitions={self.n_partitions} is smaller than the "
                f"{len(silos)} distinct {self.feature} values; every value "
                "needs at least one client."
            )

        sizes = np.array([len(s) for s in silos])
        rng = np.random.default_rng(self.random_state)
        group_ids = np.full(len(df), -1, dtype=int)
        gid = 0
        for positions, m in zip(silos, self._subsilo_counts(sizes)):
            free = len(positions) - m * self.min_samples
            if free < 0:
                raise ValueError(
                    f"{self.feature} silo of {len(positions)} rows cannot give "
                    f"{m} sub-silos min_samples={self.min_samples} each."
                )
            positions = positions.copy()
            rng.shuffle(positions)
            weights = rng.dirichlet([self.subsilo_alpha] * m)
            counts = self.min_samples + self._largest_remainder(free, weights)
            cursor = 0
            for take in counts:
                group_ids[positions[cursor : cursor + take]] = gid
                cursor += take
                gid += 1
        return group_ids
