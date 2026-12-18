# Train / test structure

[← README](../README.md)

Three Hydra entry points. Each one logs to the Aim repo in `./.aim` (the
working directory) and writes artefacts under `./work_dirs/<scheme>/`:

```
files/train_N28.csv ─► partitioner ─► K client splits ─► FL rounds ─► work_dirs/<scheme>/model_round_XXXX.pth
                                                                               │
files/test_N28.csv ─────────────────────────────► test_aim.py ◄────────────────┤──► roc_prc.csv, test_metrics.json
                                                  drc_augmented_metrics.py ◄───┘──► augmented_metrics.csv
```

| Script | Default config dir | Purpose |
|---|---|---|
| `train_aim.py` | `./config` (`./colab_config` on branch `colab_test_configs`) | Federated training of one partitioning scheme |
| `test_aim.py` | same as `train_aim.py` | Central evaluation of the saved global checkpoint, ROC / PR sweep |
| `drc_augmented_metrics.py` | `./config` | Extra per-sample error metrics on the same checkpoint |

```bash
python train_aim.py --config-name=fedavg_train_feature_hierarchical
python test_aim.py  --config-name=fedavg_test_feature_hierarchical
python drc_augmented_metrics.py --config-name=fedavg_augmented_metrics_feature_hierarchical

# FedEDA example (specify --config-path=config when the script defaults to ./colab_config)
python train_aim.py --config-path=config --config-name=fededa_train_feature_hierarchical_groupnorm
python test_aim.py  --config-path=config --config-name=fededa_test_feature_hierarchical_groupnorm
```

Configs are described in [config_guide.md](config_guide.md). Run every
command from the repo root: the configs use paths relative to it
(`./files/...`, `./work_dirs/...`).

## Data

### Feature / label tensors

One `.npy` file per sample, named after the metadata `filename` column:

```
<root>/feature/<filename>.npy   # H x W x 9 (macro region, cell density, RUDY, pin RUDY, congestion maps)
<root>/label/<filename>.npy     # H x W x 1 DRC violation map
```

- **Loading.** `datasets/drc_dataset.py` loads each pair, transposes it to
  channel-first and casts it to float32.
- **Pointing configs at the data.** Configs set the two folders through
  `data.feature_dir` / `data.label_dir`.
- **Keep both folders siblings, named exactly `feature/` and `label/`.**
  The ROC / PR sweep in `test_aim.py` builds label paths from the parent of
  `feature_dir` plus the relative paths in `files/ann_test_N28.csv`.

### Metadata CSVs (`files/`)

| File | Rows | Content |
|---|---|---|
| `train_N28.csv` | 7,077 | Training set: RISCY-a, RISCY-b, RISCY-FPU-a, RISCY-FPU-b |
| `test_N28.csv` | 3,164 | Test set: zero-riscy-a, zero-riscy-b |
| `train_N28_train.csv` / `train_N28_val.csv` | 6,340 / 737 | Train/val split of `train_N28.csv` (val = part of RISCY-a) |
| `ann_test_N28.csv` | 3,164 | Two-column `feature/<f>.npy,label/<f>.npy` list for the ROC / PR sweep |
| `all_N28.csv` | 10,242 | Same two-column format, all N28 samples |
| `*_N14.csv` | – | CircuitNet-N14 metadata, for feature-distribution comparison only (no DRC labels) |

- **The split is design-held-out.** The test designs (zero-riscy) never
  appear in training.
- **Metadata columns** (N28): `filename, sample_id, design_name,
  macro_count, clock, utilization, macro_placement, power_mesh,
  filler_insertion`, parsed from the CircuitNet filename convention.
- **Partitioning reads these columns.** Partitioners group clients on
  them, and `filename` is the join key to the `.npy` files.
- **Circuit metadata CSV (FedEDA only).** `strategy.type: fededa` also reads a
  per-design CSV from `data.circuit_metadata_csv` (e.g.
  `./files/circuit_metadata_N28.csv`) with columns
  `design_name, p, sigma, circuit_size` (Rent's parameter, net-degree spread,
  and circuit size). It is attached per partition after partitioning completes,
  so client splits stay bit-identical to FedAvg/FedProx.
- **Don't run `build_all_metadata.sh`.** It used to regenerate these CSVs,
  but the translator it calls (`create_metadata_files.py`) is no longer in
  the repo. The CSVs are committed, so they don't need regenerating.

## Training (`train_aim.py`)

1. **Run setup.** Hydra resolves the config, then an Aim `Run` is opened
   under `experiment`, storing the whole config as `hparams` and `tag` as a
   run tag.
2. **Seeds and device.** Seeds torch / numpy / random with `runtime.seed`
   and picks the device (`runtime.cpu`, `runtime.gpu`).
3. **Partitioning.** Loads `data.metadata_csv`, builds the partitioner from
   `partitioning.type`, and splits the raw rows into `n_partitions` client
   DataFrames (before any strategy-specific dataset wrapper runs). The
   per-client factor histograms are logged to Aim at step 0.
4. **Clients & pre-training setup.** Builds the strategy (`strategy.type`:
   `fedavg`, `fedprox`, or `fededa`) and model factory (`models._build_model_fn`,
   which eagerly validates `model.loss_type` and attaches `model.loss_fn` /
   `model.loss_type` to every model instance). Creates one `DataLoader` and one
   client per partition. For `fededa`, each client dataset is wrapped in
   `FedEDADataset`, and `FedEDAServer.exchange_metadata_bounds()` runs **once**
   before round 1 across all `K` clients to merge per-client min/max bounds
   into global bounds and broadcast them back (without touching
   `download_bytes` / `upload_bytes`).
5. **Rounds.** Runs `training.num_rounds` synchronous rounds:
   - **Selection.** The server samples `strategy.round_clients` clients with
     its own RNG seeded from `runtime.seed`, so the selection sequence
     doesn't depend on the partitioning scheme.
   - **Local training.** Each selected client loads the global weights and
     runs **`strategy.local_epochs` minibatch steps** (a step cap, not
     epochs) with **AdamW** (betas `0.9` / `0.999`, optional
     `strategy.weight_decay` default `1e-4`; SGD has been removed) and
     `CosineRestartLr` restarting every round, minimizing `model.loss_fn`:
     - **FedAvg** minimizes `task_loss` directly.
     - **FedProx** adds `mu/2 * ||w - w^t||^2` to `task_loss`; `train_loss`
       still reports pure `task_loss`, and the proximal term goes to Aim as
       `Client Prox Loss` / `Mean Client Prox Loss`.
     - **FedEDA** computes CPU float64 batch means `(p_bar, sigma_bar,
       size_bar)`, adaptive weights `alpha_x = (x_max - x_min) /
       (max(x_bar - x_min, 0) + eps)` using the global bounds, and adds
       `(alpha_size * gamma_size + alpha_sigma * gamma_sigma + alpha_p *
       gamma_p) * ||w - w^t||^2` (no `0.5` factor) to `task_loss`; `train_loss`
       still reports pure `task_loss`, and the regularization term, adaptive
       weights, and effective coefficient go to Aim as extra client metrics.
   - **Parallelism.** Up to 6 clients train in parallel threads, each on its
     own CUDA stream.
   - **Aggregation.** The server averages the returned weights, weighted by
     client sample count (`WeightedAverageAggregator` for FedAvg, FedProx, and
     FedEDA).
   - **Logging.** Per-round metrics go to Aim, plus a
     `[round NNNN] selected=[...] mean_loss=... round=...s` line to stdout.
6. **Checkpoints.** One every `training.save_freq_rounds` rounds
   (`model_round_XXXX.pth`), plus `global_model_final.pth` at the end.
7. **Summary.** Logs client participation and communication cost, then a
   `summary` dict on the run.

There is no resume: an interrupted run restarts from round 0.

## Testing (`test_aim.py`)

1. **Model.** Loads the global checkpoint into `model.type` via
   `models.load_model` (strict `load_state_dict`, so RouteNet and
   RouteNetGroupNorm checkpoints aren't interchangeable), then optionally
   attaches `model.loss_fn` / `model.loss_type` if `model.loss_type` is set.
2. **Per-sample metrics.** Runs every sample of `data.metadata_csv` with
   batch size 1. Each metric in `evaluation.eval_metric` is logged as
   `Test <M> (dist)`, and averaged as `Avg <M>`. If the test config's
   `model` block sets `loss_type`, the training loss is also computed
   (`Test Loss (dist)`, `Avg Loss`); putting `loss_type` under `strategy`
   raises `ValueError`.
3. **ROC / PR sweep** (`evaluation.plot_roc: true`):
   - It saves every prediction to `<save_path>/test_result/` and runs the
     multi-threshold sweep. Labels are binarised at `evaluation.threshold`.
   - The sweep writes `<save_path>/roc_prc.csv`, then prints **ROC-AUC**
     (`AUC of ROC`) and **PR-AUC** (printed as `PRC numerator`).
   - Accuracy, precision, the TP/TN/FP/FN counts at prediction-score
     threshold 0.1, and the macro ROC curve (`ROC_TPR` / `ROC_FPR`) go to
     Aim.
4. **Summary.** Writes `<save_path>/test_metrics.json`.

**ROC-AUC and PR-AUC are only printed.** They aren't stored in Aim or in
`test_metrics.json`. Recompute them from the repo root with
`utils.metrics.roc_prc("work_dirs/<scheme>")`, which reads `roc_prc.csv`.
Always report PR-AUC next to ROC-AUC: the labels are heavily imbalanced.
The centralised RouteNet reference is ROC-AUC 0.95 / PR-AUC 0.63.

## Augmented metrics (`drc_augmented_metrics.py`)

Evaluates the same checkpoint with `NRMS`, `NRMS_design_with_violations`,
`NRMS_nonzero`, `MAE`, `MAE_design_with_violations` and `MAE_nonzero`:

- **Units.** MAE values are multiplied by `evaluation.label_scale` (200),
  so they're in violations per cell.
- **Undefined values.** The `*_design_with_violations` / `*_nonzero`
  variants are NaN on samples without violations; those samples are left
  out of the averages.
- **Outputs.** Per-sample values go to `<save_path>/augmented_metrics.csv`,
  averages to Aim as `Test Avg <M>`.

## Outputs

| Path | Written by | Content |
|---|---|---|
| `.aim/` | all scripts | Aim repo (all runs) |
| `outputs/<date>/<time>/` | Hydra | Resolved config, overrides, log of each invocation |
| `work_dirs/<scheme>/model_round_XXXX.pth` | train | Periodic global checkpoints |
| `work_dirs/<scheme>/global_model_final.pth` | train | Final global weights (same weights as the last periodic checkpoint) |
| `work_dirs/<scheme>/test_result/*.npy` | test | Per-sample predictions (~0.8 GB for the N28 test set) |
| `work_dirs/<scheme>/roc_prc.csv` | test | Threshold sweep (source of ROC-AUC / PR-AUC) |
| `work_dirs/<scheme>/test_metrics.json` | test | Averages of the per-sample metrics |
| `work_dirs/<scheme>/augmented_metrics.csv` | augmented metrics | Per-sample NRMS / MAE |

`.aim/`, `outputs/` and `work_dirs/` are gitignored.

On Colab, `run_on_colab.ipynb` also copies each `.pth` to Google Drive as
soon as it's written. `test_on_colab.ipynb` writes its test outputs to
`work_dirs/colab_tests/<checkpoint folder>/<checkpoint name>/` instead of the
config's `save_path` ([colab.md](colab.md)).

## Aim metrics

**Training** (context `subset=train`; per-client metrics also carry
`client_id`):

| Name | Step | Meaning |
|---|---|---|
| `partitions`, `partitions/<column>` | 0 | Partition sizes and per-client factor histograms |
| `Client Train Loss`, `Client Update Time (s)` | round | Per participating client |
| `Client Download (MB)`, `Client Upload (MB)` | round | State-dict bytes shipped each way, measured |
| `Mean Client Train Loss`, `Round Time (s)`, `Aggregation Time (s)`, `Round Comm Cost (MB)` | round | Per round, averaged over participants only |
| `Client Prox Loss`, `Mean Client Prox Loss` | round | **FedProx only:** per-client and participant-mean proximal penalty |
| `Client Eda Reg Loss`, `Client Alpha P`, `Client Alpha Sigma`, `Client Alpha Circuit Size`, `Client Eda Reg Coeff` (plus `Mean Client ...`) | round | **FedEDA only:** per-client and participant-mean adaptive regularization penalty, per-attribute `alpha_*` factors, and effective regularization coefficient |
| `client_rounds`, `Client Rounds Participated` | 0 | Participation over the whole run |
| `download_cost`, `upload_cost`, `total_comm_cost`, `Client Total * (MB)` | 0 | Cumulative communication per client |

**Test** (context `subset=test`): `Test <M> (dist)`, `Avg <M>`, `Test Loss (dist)` /
`Avg Loss` (if `model.loss_type` is set), `Test Accuracy`, `Test Precision`,
`Confusion TP/TN/FP/FN`, and the `ROC_TPR` / `ROC_FPR` curves (context
`type=curve`).

## Inspecting results

- **Aim UI.** `aim up` from the repo root, then open http://127.0.0.1:43800.
- **Notebooks.** The ones in `usefull_notebooks/` (`show_result.ipynb`,
  `show_loss.ipynb`, `show_sweep_clients_result.ipynb`, ...) open the Aim
  repo with `Repo(path=os.getcwd())`, and `roc_prc()` resolves paths
  against the working directory. Start Jupyter from the repo root.

## Batch runs

`run_all_experiments.sh` runs `train_aim.py` then `test_aim.py` for a list
of config IDs. It resolves each ID to
`<CONFIG_DIR>/fedavg_<ID>_{train,test}.yaml`, passes the folder with
`--config-path`, and checks that every config exists before starting.
`CONFIG_DIR` and the ID lists are set at the top of the script and must point
at an existing config folder:

```bash
./run_all_experiments.sh              # every ID in the lists
./run_all_experiments.sh FH_c5 iid_c5 # only these IDs
```

## Known limitations

- **No resume.** `train_aim.py` can't continue from a checkpoint.
- **Keep `evaluation.metadata_csv: null` in train configs.**
  `utils/aim_tracking.py` passes `evaluation.threshold` where
  `models.evaluate_global_model` expects the strategy config, so the
  per-round evaluation crashes if it's enabled.
- **ROC-AUC / PR-AUC aren't in Aim** (see Testing above).
