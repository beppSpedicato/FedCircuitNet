# FedCircuitNet

Federated Learning experiment on CircuitNet-N28 dataset for DRC Violation spotting.

FL clients simulate EDA design teams that each own a slice of CircuitNet-N28.
A RouteNet model is trained with FedAvg to predict DRC hotspot maps. The
research contribution is the **data partitioning**: how the N28 samples are
split across clients (IID, Dirichlet, K-means, feature-hierarchical,
design sub-silos).

| Guide | Contents |
|---|---|
| [docs/environment.md](docs/environment.md) | Python 3.11 env, version overrides, torch on CUDA |
| [docs/train_test.md](docs/train_test.md) | Data splits, train / test / metrics pipeline, outputs, Aim metrics |
| [docs/config_guide.md](docs/config_guide.md) | Every YAML block and field, partitioner reference |
| [docs/colab.md](docs/colab.md) | Training and testing on a Colab T4 from VS Code, checkpoint copies to Drive |

## Python requirements

### Python environment setup (3.11)

Python 3.11 is required: the pinned `aim==3.19.2` has no wheels for newer
Pythons, and `hydra-core==1.3.2` breaks on 3.14. The pinned
`requirements.txt` needs three overrides to install next to a recent torch,
so install with [uv](https://docs.astral.sh/uv/):

```bash
printf 'typing-extensions>=4.10\nscikit-image==0.20.0\npsutil>=5.9.8\n' > /tmp/overrides.txt
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt torch==2.11.0 \
    --override /tmp/overrides.txt --torch-backend cu126   # macOS / CPU: drop --torch-backend
source .venv/bin/activate
```

Why each override is needed, and the verified versions:
[docs/environment.md](docs/environment.md#install).

### Torch on cuda

`torch` is not in `requirements.txt`: install it with the CUDA build that
matches the machine through `--torch-backend`.

- **`cu126` is the default.** It runs on any CUDA 12 driver (≥ 525) and
  covers sm_50–sm_90, the T4 (sm_75) included.
- **`cu128` / `cu130`** add Blackwell. `cu130` needs a CUDA 13 driver
  (≥ 580).
- **`auto`** detects the build from the installed driver.

Check that the GPU is usable:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

Details: [docs/environment.md](docs/environment.md#torch-on-cuda).

## Train test structure

Three Hydra entry points, all logging to the Aim repo in `./.aim`:

| Script | Does | Writes to `work_dirs/<scheme>/` |
|---|---|---|
| `train_aim.py` | Partitions `files/train_N28.csv` into K clients and runs FedAvg rounds | `model_round_XXXX.pth`, `global_model_final.pth` |
| `test_aim.py` | Evaluates the global checkpoint on `files/test_N28.csv`, runs the ROC / PR sweep | `roc_prc.csv`, `test_metrics.json`, `test_result/` |
| `drc_augmented_metrics.py` | Per-sample NRMS / MAE on the same checkpoint | `augmented_metrics.csv` |

```bash
python train_aim.py --config-name=fedavg_train_feature_hierarchical
python test_aim.py  --config-name=fedavg_test_feature_hierarchical
aim up    # browse the runs at http://127.0.0.1:43800
```

- **The split holds out whole designs.** Training uses the four RISCY
  designs (7,077 samples); testing uses zero-riscy-a/b (3,164).
- **Report PR-AUC next to ROC-AUC.** `test_aim.py` prints both (reference
  RouteNet: 0.95 / 0.63), but neither is stored in Aim.
- **Training can't resume.** An interrupted run restarts from round 0.

Details (data layout, step-by-step pipeline, Aim metric names, batch runs,
known limitations): [docs/train_test.md](docs/train_test.md).

## YAML config guide

Each run is fully described by one YAML file under `config/`, selected with
`--config-name` (no `.yaml`). Any field can be overridden from the CLI
(`training.num_rounds=2`, `++tag=debug`). Each partitioning scheme has a
`fedavg_train_*` / `fedavg_test_*` / `fedavg_augmented_metrics_*` set.

- **The three files of a set must agree.** Train `training.save_path`, the
  test `checkpoint` folder and both `evaluation.save_path` must match, and
  so must `model.type`.
- **The shipped configs hardcode `/home/spedicato/...` data paths.**
  Override `data.feature_dir` / `data.label_dir` elsewhere.

Field-by-field reference, partitioner options and how to add a scheme:
[docs/config_guide.md](docs/config_guide.md).

## Guide to run train on colab

Last modification: 14/12/2026

### Requirements

- **The preprocessed dataset on Google Drive,** with the structure
  `DRC/feature` + `DRC/label` (or an archive of it). A notebook to prepare
  it will be available soon.
- **Access to that Google Drive.**
- **VS Code** with the Jupyter and Colab (`google.colab`) extensions.
- **A T4 GPU Colab instance:** `Select Kernel` → `Colab` → `New Colab
  Server` → GPU → T4.
- **The notebook paths set to your values** in the first code cell
  (`DRIVE_DATA`, `RUNS_DIR`, `TRAIN_CFG` / `TEST_CFG`, `BRANCH`).
- **Your config changes pushed** to a fork or separate branch of this repo:
  the notebook clones `REPO_URL` @ `BRANCH`, so only pushed changes reach
  Colab.

### What the notebook does

1. Checks for a T4 GPU and mounts Google Drive.
2. Clones the repo and builds a Python 3.11 env on the Colab server.
3. Copies the preprocessed dataset from Drive to the Colab instance's local
   disk.
4. Restores earlier runs from Drive, then runs the train (and the test).
   Every checkpoint is copied to Drive (`fedcircuitnet_runs/checkpoints/<datetime>_<config>/`)
   as soon as it's saved, so it survives a disconnect.
5. Saves the Aim repo (`.aim/` + `work_dirs/`) to Google Drive, to be viewed
   locally with `aim up`.

### RUN

Run the notebook `usefull_notebooks/run_on_colab.ipynb`:

1. **Smoke run.** Start with `SMOKE = True`. It's a 3-round timing run that
   prints an estimate for the full run.
2. **Real run.** Set `SMOKE = False` and run all again. On a T4, the
   feature-hierarchical config ran at ≈34 s per round, i.e. ≈1.9 h for
   200 rounds.

**Test only.** To test a checkpoint already on Drive without training, run
`usefull_notebooks/test_on_colab.ipynb`. Set `CKPT_PATH` to the `.pth` on the
Drive mount and `TEST_CFG` to a test config with the same `model.type`. The
results are exported to Drive like the train notebook's.

Full guide (parameters, cell by cell, checkpoints on Drive, test-only
notebook, viewing results locally, troubleshooting): [docs/colab.md](docs/colab.md).
