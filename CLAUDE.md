# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

FedCircuitNet is the **implementation** of the thesis project: a federated
learning pipeline for DRC violation prediction on CircuitNet-N28, where FL
clients simulate EDA design teams and the research contribution is the
**data partitioning scheme**.

`../../CLAUDE.md` (repo root, `fl_chip_thesis/`) holds the research
methodology — dataset properties, filename conventions, analysis phases and
pre-registered decision thresholds. **Read it for "why"; read this file for
"how the code works".** Do not duplicate methodology here.

## Commands

```bash
# Environment (Python 3.11)
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

# Build metadata CSVs: translates upstream CircuitNet two-column ann-files
# into the filename+factor schema this repo needs. N28/N14 schema is
# auto-detected per file.
./build_all_metadata.sh
python create_metadata_files.py --input=<ann.csv> --output=files/<name>.csv

# Train / test one scheme (Hydra picks the config by name, no .yaml suffix)
python train_aim.py --config-name=fedavg_train_feature_hierarchical
python test_aim.py  --config-name=fedavg_test_feature_hierarchical

# All 20261007_configs/ triples sequentially (iid/FH x c5/c10/c20, FH_400r)
./run_all_experiments.sh

# Any nested config field is overridable from the CLI
python train_aim.py --config-name=fedavg_train_iid \
    training.num_rounds=2 strategy.local_epochs=2 runtime.cpu=true \
    partitioning.n_partitions=4 data.metadata_csv=./files/train_N28.csv
```

There is **no test suite, linter or build step**. Verify changes by running a
short training job with `training.num_rounds` / `strategy.local_epochs`
overridden, or by exercising a partitioner directly against
`files/train_N28.csv` (7,077 rows) and asserting the partition is complete and
disjoint. `partitioning_analysis.ipynb` compares partitioners; `show_result.ipynb`
reads training/test results back out of the local Aim repo.

## Architecture

**Everything is config-driven through four independent registries.** Adding a
variant never requires touching `train_aim.py` / `test_aim.py` — implement the
class, register it, then name it in a YAML `type:` field.

| Registry | Location | Selected by |
|---|---|---|
| `PARTITIONER_REGISTRY` | `partitioning/__init__.py` | `partitioning.type` |
| `PREPROCESSOR_REGISTRY` | `partitioning/preprocessing.py` | `partitioning.preprocessing[].type` |
| `MODEL_REGISTRY` | `models/__init__.py` | `model.type` |
| `STRATEGY_REGISTRY` | `federated/strategies/__init__.py` | `strategy.type` |

Each registry has a `_build_*` / `build_*` helper that pops `type` and forwards
the remaining config keys as kwargs. Partitioners accept `**kwargs` so extra
YAML keys are tolerated.

### FL pipeline (template method)

`FederatedStrategy.train()` (`federated/strategy.py`) owns the entire pipeline:
take partitions → build a `DataLoader` per partition (via `_build_dataset()`) →
build clients → build server (via `_build_server()`) → run `_before_training()`
→ run synchronous rounds → collect `RoundStats`. Concrete strategies implement
`_build_client()` and `_build_aggregator()`, and may optionally override
`_build_dataset()`, `_build_server()`, and `_before_training()`.

**Local optimization & model-level loss.** All strategies train locally with
**AdamW** (betas `0.9` / `0.999`, optional `strategy.weight_decay` defaulting
to `1e-4`) and `CosineRestartLr` — SGD (`strategy.optimizer`,
`strategy.momentum`) has been removed and passing those keys raises
`ValueError`. Task loss selection lives under `model:` (`model.loss_type` and
any `biased_loss_*` / `loss_weight` / `reduction` / `sample_wise` keys);
`models/__init__.py` eagerly validates `model.loss_type` in `_build_model_fn()`
and attaches `model.loss_fn` / `model.loss_type` to each built model (in
`load_model()`, `state_dict` is loaded strictly before attaching optional
`loss_fn` and moving to `device`). `FedAvgClient.local_update()`,
`evaluate_global_model()`, and `test_aim.py` read `model.loss_fn` /
`model.loss_type`; leaving `loss_type` (or `biased_loss_*`) under `strategy:`
raises `ValueError`.

- **FedAvg** (`federated/strategies/fedavg/`, `strategy.type: fedavg`): local
  AdamW + `CosineRestartLr` minimizing `model.loss_fn`, server-side
  sample-weighted average (`WeightedAverageAggregator`). Strategy factories
  share config parsing through `fedavg_kwargs()`.
- **FedProx** (`federated/strategies/fedprox/`, `strategy.type: fedprox`):
  `FedProxStrategy` subclasses `FedAvgStrategy` (same sampling and aggregator),
  and `FedProxClient` subclasses `FedAvgClient`, overriding
  `_begin_local_update(model)` (snapshots `w^t`) and
  `_local_objective(model, task_loss, batch_meta=None)` (adds
  `mu/2 * ||w - w^t||^2`). `mu: 0` is bit-identical to FedAvg. Sample configs:
  `config/fedprox_{train,test}_feature_hierarchical_groupnorm.yaml`.
- **FedEDA** (`federated/strategies/fededa/`, `strategy.type: fededa`):
  extends `FedAvgStrategy` with circuit-metadata-adaptive proximal
  regularization while keeping FedAvg's `WeightedAverageAggregator`. Requires
  `data.circuit_metadata_csv` (columns `design_name, p, sigma, circuit_size`)
  and `strategy.{gamma_p, gamma_sigma, gamma_size}` (plus optional
  `strategy.eps`, default `1e-8`). Partitioning still runs on raw `metadata_df`
  before `_build_dataset()` wraps each partition in `FedEDADataset`, so client
  splits are bit-identical to FedAvg/FedProx. Before round 1,
  `FedEDAServer.exchange_metadata_bounds()` runs once across all `K` clients
  (via `_before_training()`), merges local min/max bounds into global
  `CircuitMetadataBounds`, and broadcasts them back without touching
  `download_bytes` / `upload_bytes`. At each local step, `FedEDAClient`
  computes CPU float64 batch means `(p_bar, sigma_bar, size_bar)`, adaptive
  weights `alpha_x = (x_max - x_min) / (max(x_bar - x_min, 0.0) + eps)`, and
  adds `(alpha_size * gamma_size + alpha_sigma * gamma_sigma + alpha_p *
  gamma_p) * ||w - w^t||^2` (no `0.5` factor) to `task_loss`, while
  `train_loss` still reports pure `task_loss`. Sample configs:
  `config/fededa_{train,test}_feature_hierarchical_groupnorm.yaml`.

Any client metric other than `train_loss` / `num_local_steps` is forwarded in
`ClientRoundStats.extra_metrics` and logged to Aim as `Client <Title>` plus
`Mean Client <Title>` — e.g. `Client Prox Loss` for FedProx, and
`Client Eda Reg Loss`, `Client Alpha P`, `Client Alpha Sigma`,
`Client Alpha Circuit Size`, `Client Eda Reg Coeff` (plus their
`Mean Client ...` counterparts) for FedEDA.

`FederatedServer` (`federated/server.py`) runs clients through a
`ThreadPoolExecutor`, one CUDA stream per client so their GPU work overlaps.

### Partitioning (the project's core contribution)

Two families under `partitioning/`:

- **Direct** — `IIDPartitioner`, `DirichletPartitioner` implement
  `DatasetPartitioner.partition()` themselves.
- **FedChip-style** — `FedChipPartitioner` (`partitioning/base.py`) implements
  `partition()` as a shared two-stage template: subclasses supply
  `_assign_groups(df) -> group_ids`, then the base applies the FedChip
  ownership + spillover stage (each client keeps `cluster_share`, default 80 %,
  of its group; the rest is redistributed across all clients via a fresh
  `Dirichlet(dirichlet_alpha)` draw). Subclasses:
  - `KMeansClustering` — groups from QuantileTransformer → StandardScaler →
    PCA → k-means on the metadata matrix.
  - `FeatureHierarchicalPartitioner` — groups from a recursive top-down split
    on an **ordered list of raw metadata columns** given in config. No
    preprocessing by design: there is no distance metric here, only exact
    grouping, and this keeps clients describable in EDA terms and avoids the
    circularity of feeding cluster labels back in as client labels.
  - `DesignSubsiloPartitioner` (`design_subsilo`) — groups from `design_name`
    alone: each design owns `K // n_designs` clients (remainder to the largest
    designs) and its rows are dealt to them with `Dirichlet(subsilo_alpha)`
    quantity skew. Fixes design-only FH, whose `K - n_designs` surplus clients
    start empty and are filled by the spillover alone.

All partitioners expose `stratify_cols`, which `train_aim.py` uses to log
per-partition factor histograms to Aim at round 0.

**Preprocessing (`partitioning/preprocessing.py`) is invisible downstream by
design.** `DatasetPartitioner._views(df)` returns a `(work, out)` pair: every
transform in the `partitioning.preprocessing` block is applied to `work`, which
is what the partitioner groups on, but only transforms flagged
`keep_in_output: true` are applied to `out`, which is what the returned
partitions are sliced from. So a client can be *formed* on a coarsened factor
while every row it hands back — and therefore the Aim histograms, the JS /
coverage tables in `partitioning_analysis.ipynb`, and `DRCDataset` — still
carries the raw metadata value. Both frames keep the input row order, so the
positional assignment computed on `work` indexes `out` unchanged; transforms
must be row-preserving for this to hold.

`rank_utilization` is the one shipped transform (`PARTITIONING_ANALYSIS.md`
§4.1): utilization's five N28 levels collapse to `low` (0.70, 0.75) / `medium`
(0.80) / `high` (0.85, 0.90), cutting the design × utilization grid from 30
cells to 18. It is enabled only in `fedavg_train_feature_hierarchical.yaml`;
the iid / dirichlet / kmeans configs carry it commented out so those baselines
stay comparable to already-run results. The ranked column becomes an *ordered*
`Categorical`, which two consumers depend on: `_split` groups with `sort=True,
observed=True` so ranks sort low→high (not alphabetically) and empty ranks
don't consume split budget, and `_prepare_matrix` maps ordered categoricals to
integer codes instead of one-hot so a ranked factor keeps the single-column
weight the raw numeric factor had.

### Data flow

`files/*.csv` (one row per sample: `filename` + design factors) → partitioner
→ per-client DataFrame → `DRCDataset` (`datasets/drc_dataset.py`) loads
`{feature_dir}/{filename}.npy` (9×H×W) and `{label_dir}/{filename}.npy`.
`filename` is the join key throughout and is required by `_validate()`.

### Config contract

Train configs carry `data / partitioning / model / strategy / runtime /
training / evaluation`. `model.loss_type` is required in train configs (and
optional in test configs to also compute `Test Loss` / `Avg Loss`). When
`strategy.type: fededa`, `data.circuit_metadata_csv` is required. **Test
configs have no `partitioning` block** — `test_aim.py` evaluates the saved
global checkpoint centrally over the whole test CSV, then runs the
multi-threshold ROC/PR-AUC sweep from `utils/metrics.py`. Config pairs must
agree: `training.save_path` (train) == `checkpoint`'s parent dir and
`evaluation.save_path` (test).

## Gotchas

- **`strategy.local_epochs` is a step cap, not epochs.** `FedAvgClient.local_update`
  iterates the loader once and breaks after `local_epochs` minibatches. The LR
  schedule (`CosineRestartLr`) restarts each round over that step budget.
- **`build_loss()` mutates its argument** — it `pop`s `loss_type` off the dict.
  Calling it twice on the same dict raises `KeyError`. `models/__init__.py`
  (`_build_model_fn` / `_attach_loss`) always passes a shallow `dict(model_cfg)`
  copy so caller configs are never mutated.
- **In-training validation is currently broken.** `train_aim.py:195` passes
  `threshold` (a float) into the `strategy_cfg` parameter of
  `_evaluate_global_model`, which then does `strategy_cfg['eval_metric']`. All
  shipped configs set `evaluation.metadata_csv: null`, so it never fires. Fix
  the call site before enabling per-round eval.
- **Client sampling is `strategy.round_clients` (default 10).**
  `FederatedServer.select_clients` draws that many client indices per round via
  `torch.randperm(K)[:round_clients]` on a **dedicated** generator seeded from
  `runtime.seed` — sharing the global RNG would make the selection sequence
  depend on how much of it local training consumed, and therefore on the
  partitioning scheme. Values above `n_partitions` are clamped (with a printed
  notice); set it equal to `n_partitions` for full participation.
  `RoundStats.client_stats` and `selected_client_ids` cover **participants
  only**, so per-round means are over `m`, not `K`. Participation is counted in
  `server.selection_counts` (a `K`-long list, exposed as
  `strategy.selection_counts`) and logged at the end of the run as the
  `client_rounds` Aim histogram plus one `Client Rounds Participated` scalar
  per client.
- **Communication cost is measured server-side, not declared.**
  `FederatedServer` sums `numel() * element_size()` over the state dict it
  ships out (`download_bytes`) and the one it gets back (`upload_bytes`), per
  client, so mixed dtypes are exact — RouteNet's state dict is 79 tensors,
  float32 weights plus int64 `num_batches_tracked`, 0.4639 MB. Kept as two
  numbers because they only coincide for strategies that send the whole model
  both ways: FedBN would skip BN on the way up, SCAFFOLD adds control
  variates. Surfaces as `ClientRoundStats.download_mb` / `upload_mb`,
  `strategy.download_mb` / `upload_mb` (cumulative, MB, by client id), the
  `download_cost` / `upload_cost` / `total_comm_cost` Aim histograms, and
  `Round Comm Cost (MB)` per round. 1 MB = 2^20 bytes; framing overhead of a
  real transport is not modelled.
- **Configs hardcode absolute `/home/spedicato/...` feature/label paths** for the
  remote GPU box. Override `data.feature_dir` / `data.label_dir` when running elsewhere.
- **`fedavg_test_iid.yaml` and `fedavg_test_kmeans.yaml` share
  `experiment: fedavg_drc_test`.** `show_result.ipynb` disambiguates runs by
  checkpoint directory, not experiment name.
- **`utils/` and `models/routenet.py` are verbatim ports** from
  `code_examples/CircuitNet/drc_prediction`, kept identical so federated results
  stay comparable to the centralised RouteNet baseline (ROC-AUC 0.95 / PR-AUC 0.63).
  Do not "improve" them; changes must be mirrored in both places.
- **`evaluation.save_path` must be shell-safe.** `utils/metrics.py`
  `multi_process_score` copies `roc_prc.csv` into it with an unquoted
  `os.system('cp …')` and ignores the return code. With spaces or brackets in
  the path, the copy fails silently and the sweep reads a missing or stale
  `roc_prc.csv`. `test_on_colab.ipynb` limits its results folder to
  `[A-Za-z0-9_.-]` for this reason.
- **The Colab notebooks parse stdout.** `run_on_colab.ipynb` copies each
  checkpoint to Drive when it sees the `[checkpoint] round N -> path` line
  printed by `FederatedStrategy._save_checkpoint`, and its smoke estimate
  parses `[round N] … round=Xs`. Keep both formats, or update the notebook
  with them. If the checkpoint line changes, checkpoints reach Drive only
  at process exit.
- `build_metric(name)` lowercases and looks up a module global, so config
  `NRMS` / `SSIM` map to `nrms` / `ssim`. Available: `nrms`, `ssim`, `psnr`, `emd`,
  plus the DRC set used by `drc_augmented_metrics.py`: `nrms_design_with_violations`,
  `nrms_nonzero`, `mae`, `mae_design_with_violations`, `mae_nonzero`. All go
  through `input_converter`, so maps are clamped to [0, 1] and quantized to uint8
  before comparison. The `*_design_with_violations` / `*_nonzero` variants
  return NaN when the label has no violation, and the `mae*` variants take a
  `label_scale` kwarg (1 = normalized units; pass 200 to get violations/cell).
- **Always report PR-AUC alongside ROC-AUC** — the DRC labels are heavily
  imbalanced and ROC-AUC alone overstates performance.
