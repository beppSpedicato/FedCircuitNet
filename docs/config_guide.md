# YAML config guide

[← README](../README.md)

Every run is driven by one [Hydra](https://hydra.cc) YAML file. The scripts
read no other settings, so a config fully describes an experiment.

## Selecting and overriding a config

```bash
python train_aim.py --config-name=fedavg_train_iid                # config/fedavg_train_iid.yaml
python train_aim.py --config-path=colab_config --config-name=my_cfg  # another folder (absolute, or relative to the script)
python train_aim.py --config-name=fedavg_train_iid \
    training.num_rounds=2 strategy.local_epochs=2 runtime.cpu=true \
    "partitioning.features=[design_name,clock]" ++tag=debug
```

- **`--config-name` takes no `.yaml` suffix.** It is looked up in the
  script's default folder (the `config_path` of `@hydra.main`), or in
  `--config-path` if given.
  - `drc_augmented_metrics.py` always defaults to `./config`.
  - `train_aim.py` / `test_aim.py` default to `./config` on `main` and to
    `./colab_config` on branch `colab_test_configs`.
- **Override syntax.**
  - `a.b=value` overrides an existing key.
  - `+a.b=value` adds a missing key.
  - `++a.b=value` adds or overrides.
  - `~a.b` deletes a key.
- **The resolved config is saved twice.** Aim stores it as the run's
  `hparams`, and Hydra writes it to `outputs/<date>/<time>/.hydra/`.

### Config families

Shipped configs in `config/` come in sets per partitioning scheme
(`iid`, `dirichlet`, `kmeans`, `feature_hierarchical`), each also in a
`_groupnorm` variant that only swaps the model:

| File | Script |
|---|---|
| `fedavg_train_<scheme>.yaml` | `train_aim.py` |
| `fedavg_test_<scheme>.yaml` | `test_aim.py` |
| `fedavg_augmented_metrics_<scheme>.yaml` | `drc_augmented_metrics.py` |

**Contract between the files of a set.** These must agree, otherwise test
loads the wrong (or a missing) checkpoint:

- train `training.save_path` == directory of test `checkpoint` == test
  `evaluation.save_path` == augmented `evaluation.save_path`
- the same `model.type` in all three (checkpoints are loaded strictly)
- test `checkpoint` names a file train actually writes:
  `model_round_{N:04d}.pth` for N a multiple of `save_freq_rounds`, or
  `global_model_final.pth`

The shipped configs hardcode absolute `/home/spedicato/...` data paths. On
another machine, override `data.feature_dir` and `data.label_dir`.

## Train config (`fedavg_train_*.yaml`)

### Top level

| Key | Example | Meaning |
|---|---|---|
| `experiment` | `fedavg_drc_train` | Aim experiment name |
| `tag` | `iid` | Optional Aim tag (one string) |

### `data`

| Key | Meaning |
|---|---|
| `metadata_csv` | Training metadata CSV, one row per sample, must contain `filename` (e.g. `./files/train_N28.csv`) |
| `feature_dir` | Folder of `<filename>.npy` feature tensors |
| `label_dir` | Folder of `<filename>.npy` label tensors |

### `partitioning`

`type` picks the partitioner; every other key is passed to its constructor.
**Unknown keys are silently ignored**, so a misspelled key falls back to
its default. Every type takes `n_partitions` (number of clients `K`) and an
optional `preprocessing` block ([below](#partitioningpreprocessing)).

#### `iid`: stratified uniform split

| Key | Default | Meaning |
|---|---|---|
| `mode` | `features` | `features`: stratify on `stratify_cols`. `features_label`: also on `label_tier_col` (needs that column in the CSV) |
| `stratify_cols` | `[design_name, utilization, clock]` | Columns forming the strata; missing ones are skipped |
| `label_tier_col` | `tier` | Used by `mode: features_label` only |

Within each stratum the rows are shuffled and split evenly over the
clients (leftovers go to the currently smallest ones), so all clients
mirror the global mix. The shuffle uses the global numpy RNG seeded
by `runtime.seed`. The `seed:` key in `fedavg_train_iid.yaml` is not read.

#### `dirichlet`: NIID-Bench label skew on a composite key

| Key | Default | Meaning |
|---|---|---|
| `features` | required | Columns joined into a composite key (`design|clock|utilization`) |
| `alpha` | `0.5` | Dirichlet concentration: smaller means more skew |
| `random_state` | `42` | RNG seed |

Each distinct composite value is split over the `K` clients by a fresh
`Dirichlet(alpha)` draw.

#### FedChip-style partitioners (`kmeans`, `feature_hierarchical`, `design_subsilo`)

These first map every row to one of `K` groups, then apply a shared
spillover stage:

- each client keeps `cluster_share` of its own group;
- the remaining `1 - cluster_share` of every group is spread over all
  clients by a `Dirichlet(dirichlet_alpha)` draw.

`cluster_share: 1.0` turns the spillover off (hard silos).

| Key | Default | Meaning |
|---|---|---|
| `cluster_share` | `0.8` (`1.0` for `design_subsilo`) | Fraction of a group kept by its owner client |
| `dirichlet_alpha` | `0.5` | Concentration of the spillover draw |
| `random_state` | `42` | Seed for grouping and spillover |

**`kmeans`** groups by K-means (k = `K`, `n_init=10`). The metadata
matrix is prepared as: one-hot categoricals → `QuantileTransformer`
(normal) → `StandardScaler` → full `PCA`.

| Key | Default | Meaning |
|---|---|---|
| `features` | `null` | Columns to cluster on; `null` = every column except `filename`, `sample_id` |

**`feature_hierarchical`** splits recursively, top-down, on raw metadata
columns in the given order:

- The first column makes the top-level cut, the next subdivides each
  bucket, and so on.
- The client budget is shared out in proportion to group size.
- When a level has more values than the remaining budget, adjacent values
  are merged.
- Clients therefore stay describable in EDA terms ("RISCY-FPU-a at 500 MHz").

| Key | Default | Meaning |
|---|---|---|
| `features` | required | Ordered columns, most important first, e.g. `[design_name, clock, utilization]`; their combined cardinality must reach `K` |

**`design_subsilo`** gives each design `K // n_designs` clients (the
remainder goes to the largest designs) and deals the design's rows to them
with `Dirichlet(subsilo_alpha)` quantity skew.

| Key | Default | Meaning |
|---|---|---|
| `feature` | `design_name` | Column defining the silos |
| `subsilo_alpha` | `50.0` | Sub-silo size skew: large means nearly equal sizes |
| `min_samples` | `10` | Rows reserved for every sub-silo before the draw |

`K` must be at least the number of designs (4 in `train_N28.csv`).

#### `partitioning.preprocessing`

These are transforms applied to the metadata **the partitioner groups on**.
The partitions it returns keep the raw values, unless a transform sets
`keep_in_output: true`. Accepts one entry or a list; a bare string is
shorthand for `{type: <string>}`.

| `type` | Keys | Meaning |
|---|---|---|
| `rank_utilization` | `column` (`utilization`), `levels` (defaults below), `keep_in_output` (`false`), `decimals` (`6`) | Collapses N28 utilization to ordered ranks |
| `ordinal_rank` | `column` (required), `levels` (required), `keep_in_output`, `decimals` | Same mechanism for any discrete column |

`levels` is an ordered mapping `rank: [raw values]`. Declaration order is
the rank order, and a value covered by no rank is an error. The
`rank_utilization` default:

```yaml
preprocessing:
  - type: rank_utilization
    levels:
      low:    [0.70, 0.75]
      medium: [0.80]
      high:   [0.85, 0.90]
```

N14 stores utilization as whole percents (50–75), so N14 runs must pass
their own `levels`.

### `model`

| Key | Values | Meaning |
|---|---|---|
| `type` | `RouteNet`, `RouteNetGroupNorm` | RouteNet with BatchNorm, or the GroupNorm variant (no per-client running statistics) |
| `in_channels` | `9` | Feature channels |
| `out_channels` | `1` | DRC map |

### `strategy`

| Key | Example | Meaning |
|---|---|---|
| `type` | `fedavg` | Strategy from `federated/strategies`: `fedavg` or `fedprox` |
| `mu` | `0.01` | **`fedprox` only, required.** Proximal coefficient: weight of the squared distance between the local model and the round's global model; `0` is exactly FedAvg |
| `local_epochs` | `20` | **Minibatch steps per client per round** (a step cap, not epochs) |
| `learning_rate` | `2e-4` | Optimizer learning rate; cosine-decays to 1e-7 over the round's steps, restarting each round |
| `optimizer` | `adamw` | `adamw` (betas 0.9 / 0.999) or `sgd` |
| `momentum` | `0.0` | SGD momentum; ignored by AdamW |
| `weight_decay` | unset | Defaults to `1e-4` for AdamW, `0` for SGD |
| `batch_size` | `8` | Client minibatch size |
| `round_clients` | `10` | Clients sampled per round; values above `K` are clamped (`= K` for full participation) |
| `loss_type` | `BiasedMSELoss` | `L1Loss`, `MSELoss` or `BiasedMSELoss` (all scaled by 100) |
| `biased_loss_s`, `biased_loss_b` | `5`, `0.1` | `BiasedMSELoss` pixel weight `1 / (1 + exp(s * (b - target)))`: up-weights pixels with violations |
| `loss_weight`, `reduction`, `sample_wise` | `100`, `mean`, `false` | Advanced `BiasedMSELoss` options |
| `eval_metric` | `[NRMS, SSIM]` | Only read by in-training evaluation (see `evaluation`) |

Per round, a client therefore sees about `local_epochs × batch_size`
samples, however large its partition is (a small partition is cycled).

### `runtime`

| Key | Default | Meaning |
|---|---|---|
| `cpu` | `false` | `true` runs on CPU |
| `gpu` (alias `gpu_id`) | `0` | CUDA device index; `-1` uses the default CUDA device without `set_device` |
| `num_workers` | `0` | `DataLoader` workers per client |
| `seed` | `42` | Seeds torch / numpy / random, the client-selection RNG and the IID shuffle |
| `shuffle` | `true` | Shuffle client loaders |

### `training`

| Key | Example | Meaning |
|---|---|---|
| `num_rounds` | `200` | Communication rounds `T` |
| `save_path` | `./work_dirs/fedavg_iid` | Checkpoint folder; the test config must point here |
| `save_freq_rounds` | `10` | Periodic checkpoint interval; `0` keeps only `global_model_final.pth` |

### `evaluation` (train)

| Key | Example | Meaning |
|---|---|---|
| `metadata_csv` | `null` | Held-out CSV for per-round evaluation. **Keep `null`**: this path currently crashes (see [train_test.md](train_test.md#known-limitations)) |
| `batch_size`, `freq_rounds`, `threshold` | `4`, `5`, `0.1` | Used only when `metadata_csv` is set |

## Test config (`fedavg_test_*.yaml`)

No `partitioning`, `training` block.

| Key | Meaning |
|---|---|
| `experiment` | Aim experiment (shipped: `fedavg_drc_test`) |
| `data.metadata_csv` | Test CSV (`./files/test_N28.csv`) |
| `data.feature_dir`, `data.label_dir` | Must be sibling `feature/` and `label/` folders (the ROC sweep relies on it) |
| `data.ann_file` | Two-column list for the ROC / PR sweep (`./files/ann_test_N28.csv`) |
| `model` | Same as the train config |
| `strategy.type` | Tags the run. Add the train config's `loss_type` (and `biased_loss_*`) to also compute `Test Loss` |
| `checkpoint` | Checkpoint to evaluate |
| `runtime` | `cpu`, `gpu`, `num_workers`, `seed` as above |
| `evaluation.eval_metric` | Per-sample metrics: `NRMS`, `SSIM`, `PSNR`, `EMD`, `MAE`. The `*_nonzero` / `*_design_with_violations` variants return NaN on violation-free samples, which turns the `Avg` into NaN here; use them through `drc_augmented_metrics.py`, which skips NaNs |
| `evaluation.threshold` | Label value at which a pixel counts as a DRC hotspot (`0.1`) |
| `evaluation.plot_roc` | `true` runs the ROC / PR sweep (needed for ROC-AUC / PR-AUC) |
| `evaluation.save_path` | Output folder: `test_result/`, `roc_prc.csv`, `test_metrics.json` |

## Augmented-metrics config (`fedavg_augmented_metrics_*.yaml`)

| Key | Meaning |
|---|---|
| `experiment`, `tag` | Aim experiment (`fedavg_drc_augmented_metrics`) and scheme tag |
| `data.metadata_csv`, `feature_dir`, `label_dir` | As in the test config (no `ann_file`) |
| `model`, `strategy.type`, `checkpoint`, `runtime` | As in the test config |
| `evaluation.label_scale` | `200`: CircuitNet clips DRC counts at 200 and divides by 200, so MAE is reported in violations per cell |
| `evaluation.save_path` | Where `augmented_metrics.csv` is written |

The metric list is fixed in the script: `NRMS`, `NRMS_design_with_violations`,
`NRMS_nonzero`, `MAE`, `MAE_design_with_violations`, `MAE_nonzero`.

## Adding a new scheme

1. Copy the three files of the closest scheme to `fedavg_{train,test,augmented_metrics}_<new>.yaml`.
2. Change `partitioning` in the train file.
3. Give all three the same new `save_path`, and point `checkpoint` at a
   file train will write.
4. Set `tag: <new>` so the runs are easy to find in Aim.
5. Try it first with a short run:
   `training.num_rounds=2 strategy.local_epochs=2`.

A new partitioner, preprocessing transform, model or strategy class is
registered in `PARTITIONER_REGISTRY` (`partitioning/__init__.py`),
`PREPROCESSOR_REGISTRY` (`partitioning/preprocessing.py`),
`MODEL_REGISTRY` (`models/__init__.py`) or `STRATEGY_REGISTRY`
(`federated/strategies/__init__.py`), then selected by its `type:` name.
